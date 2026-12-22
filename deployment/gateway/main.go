// Staging TLS boundary. No dynamic upstream, forwarded credentials or proxy environment.
package main

import (
	"bytes"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

const maxPayload = 1 << 20

type client struct{ id, scope string }

// One client may have several keys during rotation. Never cache revocations.
func clients(file string) (map[string]client, error) {
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxPayload+1))
	if err != nil || len(data) > maxPayload {
		return nil, errors.New("client database unavailable")
	}
	out := map[string]client{}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 3 {
			return nil, errors.New("invalid client record")
		}
		id, scope, digest := fields[0], fields[1], fields[2]
		_, err := hex.DecodeString(digest)
		if len(id) > 64 || err != nil || len(digest) != 64 || strings.ToLower(digest) != digest || out[digest].id != "" || (scope != "chat" && scope != "read") {
			return nil, errors.New("invalid client record")
		}
		out[digest] = client{id, scope}
	}
	return out, nil
}

type gateway struct {
	db      string
	proxy   *httputil.ReverseProxy
	mu      sync.Mutex
	minute  int64
	counts  map[string]int
	pending chan struct{}
	now     func() time.Time
}

func (g *gateway) permit(id string) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	now := g.now().Unix() / 60
	if now != g.minute {
		g.minute = now
		g.counts = map[string]int{}
	}
	if g.counts[id] >= 30 {
		return false
	}
	g.counts[id]++
	return true
}

func newGateway(db string, upstream *url.URL) *gateway {
	return &gateway{db: db, pending: make(chan struct{}, 8), now: time.Now, proxy: &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(upstream)
			r.Out.Header = make(http.Header)
			r.Out.Header.Set("Content-Type", "application/json")
			r.Out.Trailer = nil
		},
		Transport: &http.Transport{DisableCompression: true, ResponseHeaderTimeout: 125 * time.Second},
		ErrorLog:  log.New(io.Discard, "", 0),
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, e error) {
			var networkError net.Error
			if errors.As(e, &networkError) && networkError.Timeout() {
				w.WriteHeader(504)
			} else {
				w.WriteHeader(502)
			}
		},
		FlushInterval: -1,
	}}
}

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	// Reject browser-originated requests and noncanonical paths.
	if r.Header.Get("Origin") != "" || r.RequestURI != r.URL.Path {
		w.WriteHeader(403)
		return
	}
	chat := r.Method == "POST" && r.URL.Path == "/v1/chat/completions"
	if !chat && !(r.Method == "GET" && (r.URL.Path == "/healthz" || r.URL.Path == "/readyz" || r.URL.Path == "/v1/models")) {
		w.WriteHeader(404)
		return
	}
	select {
	case g.pending <- struct{}{}:
		defer func() { <-g.pending }()
	default:
		w.WriteHeader(429)
		return
	}
	keys, err := clients(g.db)
	if err != nil {
		w.WriteHeader(503)
		return
	}
	token, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(token)))
	owner := keys[digest]
	if !ok || len(token) < 32 || len(r.Header.Values("Authorization")) != 1 || owner.id == "" {
		w.Header().Set("WWW-Authenticate", "Bearer")
		w.WriteHeader(401)
		return
	}
	if chat && owner.scope != "chat" {
		w.WriteHeader(403)
		return
	}
	if !g.permit(owner.id) {
		w.WriteHeader(429)
		return
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxPayload))
	if err != nil {
		w.WriteHeader(413)
		return
	}
	if !chat && len(data) > 0 {
		w.WriteHeader(400)
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(data))
	r.ContentLength = int64(len(data))
	r.TransferEncoding = nil
	g.proxy.ServeHTTP(w, r)
}

func tlsConfig() *tls.Config { return &tls.Config{MinVersion: tls.VersionTLS13} }

func main() {
	target, _ := url.Parse("http://127.0.0.1:8080")
	s := http.Server{
		Addr: ":8443", Handler: newGateway("/run/cozy/clients", target),
		TLSConfig:         tlsConfig(),
		ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second,
		WriteTimeout: 140 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16384,
		ErrorLog: log.New(io.Discard, "", 0),
	}
	log.Fatal(s.ListenAndServeTLS("/run/cozy/fullchain.pem", "/run/cozy/key.pem"))
}
