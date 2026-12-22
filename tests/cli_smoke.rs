use std::process::Command;

fn cozy() -> Command {
    Command::new(env!("CARGO_BIN_EXE_cozy"))
}

#[test]
fn version_prints_semver() {
    let out = cozy().arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains(env!("CARGO_PKG_VERSION")), "got {s}");
}

#[test]
fn init_creates_toml_and_doctor_works() {
    let dir = std::env::temp_dir().join(format!("cozy-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = cozy().current_dir(&dir).arg("init").output().unwrap();
    assert!(out.status.success());
    assert!(dir.join("cozy.toml").exists());

    let out = cozy().current_dir(&dir).arg("doctor").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("config       : OK"), "doctor output: {s}");
    assert!(s.contains("mock probe"), "doctor output: {s}");

    // Unknown config key must be rejected by doctor (helpful message, no panic).
    std::fs::write(dir.join("cozy.toml"), "mode = \"local\"\nbogus = 1\n").unwrap();
    let out = cozy().current_dir(&dir).arg("doctor").output().unwrap();
    assert!(out.status.success(), "doctor should report, not crash");
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("ERROR"), "expected config error message: {s}");

    let _ = std::fs::remove_dir_all(&dir);
}
