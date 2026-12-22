//! Verified downloads. Resume only with a strong validator and exact byte range.
use crate::models::registry as models;
use reqwest::header::{CONTENT_RANGE, ETAG, IF_RANGE, RANGE};
use std::{fs, path::Path, time::Duration};
use tokio::io::AsyncWriteExt;

pub struct DownloadReport {
    pub file: String,
    pub bytes: u64,
    pub resumed: bool,
}

pub(super) fn check_space(dir: &Path, bytes: u64) -> anyhow::Result<()> {
    let avail = fs2::available_space(dir)?;
    let need = bytes.saturating_add(1024 * 1024 * 1024);
    anyhow::ensure!(
        avail >= need,
        "ruang disk tidak cukup: butuh {need} byte, tersedia {avail} byte"
    );
    Ok(())
}

fn lock(path: &Path) -> anyhow::Result<fs::File> {
    // Keep the lock inode in place. Closing the descriptor releases the OS lock,
    // including when the process crashes.
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    file.try_lock()
        .map_err(|err| anyhow::anyhow!("download sedang berjalan atau lock gagal: {err}"))?;
    Ok(file)
}

fn strong(tag: &str) -> bool {
    (2..=1024).contains(&tag.len())
        && tag.starts_with('"')
        && tag.ends_with('"')
        && tag[1..tag.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b'"')
}

fn size(path: &Path) -> anyhow::Result<u64> {
    match path.symlink_metadata() {
        Ok(m) => {
            anyhow::ensure!(m.is_file(), "bukan file reguler: {}", path.display());
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                anyhow::ensure!(m.nlink() == 1, "hardlink bukan target unduhan");
            }
            Ok(m.len())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(err.into()),
    }
}

fn remove(path: &Path) -> std::io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

// The resume target is writable. Reject switched links, and never append to a
// shared inode. On Windows use a private copy because stable std lacks nlink.
fn resume_file(path: &Path, start: u64) -> anyhow::Result<tokio::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let file = fs::OpenOptions::new()
            .append(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        let meta = file.metadata()?;
        anyhow::ensure!(
            meta.is_file() && meta.nlink() == 1 && meta.len() == start,
            "target resume berubah"
        );
        Ok(tokio::fs::File::from_std(file))
    }
    #[cfg(not(unix))]
    {
        use std::io::Read;
        let dir = path.parent().unwrap();
        check_space(dir, start)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        let bytes = std::io::copy(&mut fs::File::open(path)?.take(start), &mut tmp)?;
        anyhow::ensure!(bytes == start, "target resume berubah");
        Ok(tokio::fs::File::from_std(tmp.persist(path)?))
    }
}

async fn download(
    client: &reqwest::Client,
    url: &str,
    dir: &Path,
    file: &str,
    sha: &str,
    total: u64,
) -> anyhow::Result<DownloadReport> {
    fs::create_dir_all(dir)?;
    let _guard = lock(&dir.join(format!(".{file}.lock")))?;
    let dest = dir.join(file);
    let part = dir.join(format!(".{file}.part"));
    let validator = dir.join(format!(".{file}.etag"));
    let report = |resumed| DownloadReport {
        file: file.into(),
        bytes: total,
        resumed,
    };
    if size(&dest)? == total && models::verify_sha256(&dest, sha).is_ok() {
        return Ok(report(false));
    }
    let mut start = size(&part)?;
    if start == total && models::verify_sha256(&part, sha).is_ok() {
        fs::rename(&part, &dest)?;
        remove(&validator)?;
        return Ok(report(true));
    }

    let tag = if (1..=1024).contains(&size(&validator)?) {
        fs::read_to_string(&validator).unwrap_or_default()
    } else {
        String::new()
    };
    if start >= total || !strong(&tag) {
        start = 0;
    }
    check_space(dir, total - start)?;
    let mut request = client.get(url);
    if start > 0 {
        request = request
            .header(RANGE, format!("bytes={start}-"))
            .header(IF_RANGE, &tag);
    }
    let mut response = request.send().await.map_err(reqwest::Error::without_url)?;
    if start > 0 && response.status() == 416 {
        start = 0;
        response = client
            .get(url)
            .send()
            .await
            .map_err(reqwest::Error::without_url)?;
    }
    let headers = response.headers();
    let etag = headers
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .filter(|s| strong(s));
    match response.status().as_u16() {
        200 => {
            start = 0;
            remove(&part)?;
            remove(&validator)?;
            check_space(dir, total)?;
            if let Some(value) = etag {
                use std::io::Write;
                fs::File::create_new(&validator)?.write_all(value.as_bytes())?;
            }
        }
        206 if start > 0 => {
            let range = format!("bytes {start}-{}/{total}", total - 1);
            if etag != Some(tag.as_str())
                || headers.get(CONTENT_RANGE).and_then(|h| h.to_str().ok()) != Some(&range)
            {
                remove(&validator)?;
                anyhow::bail!("ETag atau Content-Range tidak cocok. coba lagi dari awal");
            }
        }
        status => anyhow::bail!("HTTP {status} untuk {file}"),
    }
    if let Some(len) = response.content_length() {
        anyhow::ensure!(len == total - start, "Content-Length tidak cocok");
    }
    let mut out = if start > 0 {
        resume_file(&part, start)?
    } else {
        tokio::fs::File::create_new(&part).await?
    };
    let mut count = start;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(reqwest::Error::without_url)?
    {
        anyhow::ensure!(
            chunk.len() as u64 <= total - count,
            "unduhan melebihi batas"
        );
        out.write_all(&chunk).await?;
        count += chunk.len() as u64;
    }
    out.flush().await?;
    out.sync_all().await?;
    drop(out);
    anyhow::ensure!(
        count == total && size(&part)? == total,
        "ukuran tidak cocok"
    );
    if let Err(err) = models::verify_sha256(&part, sha) {
        remove(&part)?;
        remove(&validator)?;
        return Err(err);
    }
    fs::rename(&part, &dest)?;
    remove(&validator)?;
    Ok(report(start > 0))
}

pub async fn download_model(entry: &models::ModelEntry) -> anyhow::Result<Vec<DownloadReport>> {
    let dest = models::models_dir()?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(90))
        .build()?;
    let mut reports = Vec::new();
    for (file, url, sha, size) in entry.parts() {
        reports.push(download(&client, &url, &dest, &file, &sha, size).await?);
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    const HASH: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    #[test]
    fn lock_prevents_double_acquire() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let guard = lock(&path).unwrap();
        assert!(lock(&path).is_err());
        drop(guard);
        assert!(lock(&path).is_ok());
        assert!(check_space(dir.path(), u64::MAX).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn reject_linked_resume_targets() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("unrelated");
        let link = dir.path().join("part");
        fs::write(&target, b"he").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(resume_file(&link, 2).is_err());
        fs::remove_file(&link).unwrap();
        fs::hard_link(&target, &link).unwrap();
        assert!(resume_file(&link, 2).is_err());
    }

    #[tokio::test]
    async fn resumed_transfer() {
        use tokio::io::AsyncReadExt;
        let partial =
            "206 Partial Content\r\nContent-Range: bytes 2-4/5\r\nETag: \"abc\"\r\n\r\nllo";
        let full = "200 OK\r\n\r\nhello";
        for (responses, expected) in [
            (vec![partial], Some(true)),
            (vec![full], Some(false)),
            (vec!["416 Range Not Satisfiable\r\n\r\n", full], Some(false)),
            (
                vec![
                    "206 Partial Content\r\nContent-Range: bytes 1-3/5\r\nETag: \"abc\"\r\n\r\nllo",
                ],
                None,
            ),
            (
                vec![
                    "206 Partial Content\r\nContent-Range: bytes 2-4/5\r\nETag: \"xyz\"\r\n\r\nllo",
                ],
                None,
            ),
            (vec!["200 OK\r\n\r\nwrong"], None),
            (vec!["200 OK\r\n\r\ntoo long"], None),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join(".f.part"), "he").unwrap();
            fs::write(dir.path().join(".f.etag"), "\"abc\"").unwrap();
            let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", server.local_addr().unwrap());
            let handle = tokio::spawn(async move {
                for (index, resp) in responses.into_iter().enumerate() {
                    let (mut socket, _) = server.accept().await.unwrap();
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        request.push(socket.read_u8().await.unwrap());
                    }
                    let req = String::from_utf8(request).unwrap().to_lowercase();
                    assert_eq!(req.contains("range: bytes=2-"), index == 0);
                    assert_eq!(req.contains("if-range: \"abc\""), index == 0);
                    socket
                        .write_all(format!("HTTP/1.1 {resp}").as_bytes())
                        .await
                        .unwrap();
                }
            });
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap();
            let result = download(&client, &url, dir.path(), "f", HASH, 5).await;
            assert_eq!(result.ok().map(|r| r.resumed), expected);
            handle.await.unwrap();
            if expected.is_some() {
                assert_eq!(fs::read(dir.path().join("f")).unwrap(), b"hello");
            } else {
                assert!(!dir.path().join("f").exists());
            }
        }
    }
}
