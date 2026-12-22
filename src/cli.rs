use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "cozy",
    version,
    about = "CozyCarbonara: local-first AI assistant & coding agent"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Initialize CozyCarbonara config and state in current directory
    Init,
    /// Diagnose local environment (backend, model, network)
    Doctor,
    /// Show version info
    Version,
}

impl Cli {
    pub fn run(&self) -> anyhow::Result<()> {
        match &self.command {
            Command::Init => crate::doctor::cmd_init(),
            Command::Doctor => crate::doctor::cmd_doctor(),
            Command::Version => {
                println!("cozy {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
        }
    }
}
