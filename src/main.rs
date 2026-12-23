// CozyCarbonara CLI entrypoint.
// M1: init, doctor, model registry ops, local chat, serve.

mod chat;
mod cli;
mod cli_model;
mod cloud;
mod config;
mod doctor;
#[path = "harness/mod.rs"]
pub mod harness;
mod identity;
mod logging;
mod mock;
mod models;
mod research;
mod server;
mod supervisor;

use clap::Parser;
use cli::Cli;

fn main() -> anyhow::Result<()> {
    logging::init();
    let cli = Cli::parse();
    cli.run()
}
