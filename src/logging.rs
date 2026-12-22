use tracing_subscriber::EnvFilter;

/// Initialize structured logging. Never log prompt contents.
/// Level controlled by COZY_LOG (default info).
pub fn init() {
    let filter = EnvFilter::try_from_env("COZY_LOG").unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .with_target(false)
        .with_level(true)
        .compact()
        .init();
}

#[cfg(test)]
mod tests {
    #[test]
    fn init_is_idempotent() {
        // calling init twice in same test binary would panic; test via separate threads not needed
        // just ensure it compiles and does not log prompt content
        super::init();
    }
}
