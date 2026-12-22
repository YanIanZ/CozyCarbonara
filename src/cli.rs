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
    Research {
        #[command(subcommand)]
        command: Research,
    },
}

#[derive(Subcommand, Debug)]
pub enum Research {
    Inspect {
        #[arg(default_value = "Qwen/Qwen4-35B-A3B")]
        model_id: String,
    },
}

impl Cli {
    pub fn run(&self) -> anyhow::Result<()> {
        match &self.command {
            Command::Research {
                command: Research::Inspect { model_id },
            } => {
                let report =
                    tokio::runtime::Runtime::new()?.block_on(crate::research::inspect(model_id))?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
            Command::Init => crate::doctor::cmd_init(),
            Command::Doctor => crate::doctor::cmd_doctor(),
            Command::Version => {
                println!("cozy {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
        }
    }
}
