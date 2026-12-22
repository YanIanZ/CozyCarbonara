use crate::cli::ModelCommand;
use crate::models::registry as models;

pub fn run(cmd: &ModelCommand) -> anyhow::Result<()> {
    match cmd {
        ModelCommand::Search { query } => {
            let q = query.to_lowercase();
            for m in models::registry() {
                if m.alias.to_lowercase().contains(&q) || m.model_id.to_lowercase().contains(&q) {
                    println!(
                        "{:<18} {:<40} {:>8.2} GB  {}",
                        m.alias,
                        m.model_id,
                        m.total_bytes() as f64 / 1e9,
                        m.license
                    );
                }
            }
            Ok(())
        }
        ModelCommand::Pull { alias } => {
            let entry = models::find(alias).ok_or_else(|| {
                anyhow::anyhow!("alias {alias} tidak ada. coba: cozy model search")
            })?;
            println!(
                "pull {} ({} GB) ...",
                entry.alias,
                entry.total_bytes() as f64 / 1e9
            );
            let rt = tokio::runtime::Runtime::new()?;
            let reports = rt.block_on(crate::models::downloader::download_model(&entry))?;
            for r in reports {
                println!(
                    "  {} {} ({} MB)",
                    if r.resumed { "resume" } else { "done" },
                    r.file,
                    r.bytes / 1_000_000,
                );
            }
            println!("selesai: {}", models::models_dir()?.display());
            Ok(())
        }
        ModelCommand::Import { path } => {
            let src = std::path::Path::new(path);
            let alias = models::import(src, &models::models_dir()?)?;
            println!("impor lokal: {alias}");
            Ok(())
        }
        ModelCommand::List => {
            let dir = models::models_dir()?;
            println!("direktori: {}", dir.display());
            if !dir.exists() {
                println!("(kosong)");
                return Ok(());
            }
            let mut found = false;
            for m in models::registry() {
                if models::local_path(&m).is_some() {
                    found = true;
                    println!("{:<18} tersedia (cek ukuran)", m.alias);
                }
            }
            for e in std::fs::read_dir(&dir)? {
                let e = e?;
                let name = e.file_name().to_string_lossy().to_string();
                if name.ends_with(".gguf") && name.len() == 69 && e.file_type()?.is_file() {
                    found = true;
                    let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                    println!("{:<18} {:>8.2} GB (manual)", name, size as f64 / 1e9);
                }
            }
            if !found {
                println!("(kosong)");
            }
            Ok(())
        }
        ModelCommand::Verify { alias } => {
            let alias = models::canonical_alias(alias);
            let path = models::resolve_local(alias)?;
            println!("{alias}: SHA-256 OK ({})", path.display());
            Ok(())
        }
    }
}
