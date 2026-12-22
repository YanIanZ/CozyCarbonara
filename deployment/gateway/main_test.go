package main

import (
	"crypto/sha256"
	"crypto/tls"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestGateway(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" || r.Header.Get("X-Forwarded-For") != "" {
			t.Error("credential forwarded")
		}
		if r.URL.Path != "/v1/chat/completions" {
			t.Error("invalid path")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer upstream.Close()
	target, _ := url.Parse(upstream.URL)
	file := filepath.Join(t.TempDir(), "clients")
	g := newGateway(file, target)
	now := time.Now()
	g.now = func() time.Time { return now }
	a, b, c := strings.Repeat("a", 64), strings.Repeat("b", 64), strings.Repeat("c", 64)
	write := func(data string) {
		t.Helper()
		if err := os.WriteFile(file, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	test := func(token string, size, want int) {
		t.Helper()
		r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(strings.Repeat("x", size)))
		r.Header.Set("Authorization", "Bearer "+token)
		r.Header.Set("Cookie", "private")
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		if w.Code != want || (want == 200 && w.Body.String() != "data: [DONE]\n\n") {
			t.Fatalf("got %d, expected %d", w.Code, want)
		}
	}
	test(a, 1, 503)
	read := fmt.Sprintf("bob read %x\n", sha256.Sum256([]byte(a)))
	old := fmt.Sprintf("alice chat %x\n", sha256.Sum256([]byte(b)))
	fresh := fmt.Sprintf("alice chat %x\n", sha256.Sum256([]byte(c)))
	write(read + old)
	test("", 1, 401)
	test(a, 1, 403)
	test(c, 1, 401)
	test(b, maxPayload+1, 413)
	test(b, 2, 200)
	write(old + fresh)
	test(c, 2, 200)
	write(fresh)
	test(b, 2, 401)
	write(fresh + fresh)
	test(c, 2, 503)
	write(fresh)
	g.counts["alice"] = 30
	test(c, 2, 429)
	now = now.Add(time.Minute)
	test(c, 2, 200)
}

func TestTLSAndDeadline(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	defer upstream.Close()
	target, _ := url.Parse(upstream.URL)
	file := filepath.Join(t.TempDir(), "clients")
	key := strings.Repeat("e", 64)
	if err := os.WriteFile(file, fmt.Appendf(nil, "reader read %x\n", sha256.Sum256([]byte(key))), 0600); err != nil {
		t.Fatal(err)
	}
	g := newGateway(file, target)
	g.proxy.Transport.(*http.Transport).ResponseHeaderTimeout = 50 * time.Millisecond
	edge := httptest.NewUnstartedServer(g)
	edge.TLS = tlsConfig()
	edge.StartTLS()
	defer edge.Close()
	r, _ := http.NewRequest("GET", edge.URL+"/healthz", nil)
	r.Header.Set("Authorization", "Bearer "+key)
	client := edge.Client()
	client.Timeout = 5 * time.Second
	resp, err := client.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.TLS.Version != tls.VersionTLS13 || resp.StatusCode != 504 {
		t.Fatalf("TLS %x status %d", resp.TLS.Version, resp.StatusCode)
	}
}
