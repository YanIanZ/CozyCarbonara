use std::{path::Path, process::Command};

fn cli(args: &[&str], env: Option<(&str, &str)>) -> String {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cozy"));
    cmd.current_dir(dir.path())
        .args(args)
        .env_remove("COZY_MODELS_DIR")
        .env_remove("COZY_MODEL");
    if let Some((key, value)) = env {
        cmd.env(key, value);
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn cache_override_is_absolute_and_process_local() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_str().unwrap();
    let list = |value| cli(&["model", "list"], value);
    let native = list(None);
    assert!(
        Path::new(
            native
                .lines()
                .next()
                .unwrap()
                .trim_start_matches("direktori: ")
        )
        .ends_with("cozycarbonara/models")
    );
    assert_eq!(list(Some(("COZY_MODELS_DIR", "relative/path"))), native);
    assert_eq!(
        list(Some(("COZY_MODELS_DIR", path)))
            .lines()
            .next()
            .unwrap(),
        format!("direktori: {path}")
    );
}

#[test]
fn searches_new_and_old_names() {
    for alias in [
        "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS",
        "cozyqwen",
        "CozyQwen",
        "qwen4-35b-a3b",
    ] {
        let result = cli(&["model", "search", alias], None);
        assert!(result.starts_with("CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"));
        assert_eq!(result.lines().count(), 1);
    }
}

#[test]
fn model_env_selects_canonical_id() {
    for (input, expected) in [
        ("qwen4-35b-a3b", "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"),
        ("qwen3-4b", "qwen3-4b"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_cozy"))
            .current_dir(dir.path())
            .env("COZY_MODEL", input)
            .env("COZY_MODELS_DIR", dir.path())
            .args(["chat", "test"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(&format!("model pull {expected:?}")));
    }
}
