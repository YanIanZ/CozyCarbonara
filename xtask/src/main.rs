fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("version") => {
            println!("cozy {}", env!("CARGO_PKG_VERSION"));
        }
        _ => {
            eprintln!("Usage: cargo xtask <version>");
            std::process::exit(2);
        }
    }
}
