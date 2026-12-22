use crate::config::Config;
use std::path::Path;

/// Run `cozy init`: create default cozy.toml if absent.
pub fn cmd_init() -> anyhow::Result<()> {
    let path = Path::new("cozy.toml");
    if path.exists() {
        println!("cozy.toml sudah ada, tidak diubah.");
        return Ok(());
    }
    std::fs::write(path, Config::default_toml())?;
    println!("cozy.toml dibuat. Edit sesuai kebutuhan.");
    Ok(())
}

/// Run `cozy doctor`: report local environment status.
pub fn cmd_doctor() -> anyhow::Result<()> {
    println!("cozy doctor — v{}", env!("CARGO_PKG_VERSION"));
    println!("os           : {}", std::env::consts::OS);
    println!("arch         : {}", std::env::consts::ARCH);

    let backend = crate::mock::detect_backend();
    println!("backend      : {} (runtime probe)", backend);

    let cfg_path = Path::new("cozy.toml");
    if cfg_path.exists() {
        match Config::load(cfg_path) {
            Ok(cfg) => println!(
                "config       : OK (mode={:?}, model={})",
                cfg.mode, cfg.local.model
            ),
            Err(e) => println!("config       : ERROR ({})", e),
        }
    } else {
        println!("config       : belum ada (jalankan `cozy init`)");
    }

    let probe = crate::mock::mock_generate("probe");
    println!(
        "mock probe   : {} (finish_reason={})",
        probe.content, probe.finish_reason
    );
    println!("network      : mode local tidak butuh jaringan keluar");
    println!("status       : M0 skeleton OK (belum ada inferensi model asli)");
    Ok(())
}
