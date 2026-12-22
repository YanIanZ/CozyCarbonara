// CozyCarbonara CLI entrypoint.
// M0: init + doctor + smoke command skeleton.

mod cli;
mod config;
mod doctor;
mod logging;
mod mock;
mod research;

use clap::Parser;
use cli::Cli;

fn main() -> anyhow::Result<()> {
    logging::init();
    let cli = Cli::parse();
    cli.run()
}
