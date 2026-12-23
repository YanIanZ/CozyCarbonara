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
    /// Initialize CozyCarbonara config in current directory
    Init,
    /// Diagnose local environment (backend, model, config)
    Doctor,
    /// Model registry operations
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Run the CozyHarness agent loop with tools on a local CozyQwen server
    Harness {
        #[arg(long)]
        workspace: std::path::PathBuf,
        /// Model alias served by the supervisor (default from config)
        #[arg(long)]
        model: Option<String>,
        /// Objective for the agent
        prompt: String,
    },
    /// Chat with a model (local, cloud, or hybrid)
    Chat {
        /// Mode: local, cloud, hybrid
        #[arg(long, default_value = "local")]
        mode: String,
        /// Model alias (local mode)
        #[arg(long)]
        model: Option<String>,
        /// Cloud profile (cloud mode)
        #[arg(long)]
        profile: Option<String>,
        /// Explain routing decision (hybrid mode)
        #[arg(long, default_value_t = false)]
        explain_route: bool,
        /// Prompt text
        prompt: String,
    },
    /// Start the local CozyQwen browser on 127.0.0.1:18100
    Web,
    /// Start HTTP API server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Show version
    Cloud {
        #[command(subcommand)]
        command: Cloud,
    },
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

#[derive(Subcommand, Debug)]
pub enum Cloud {
    Check {
        #[arg(long)]
        profile: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelCommand {
    /// Search registry by keyword
    Search { query: String },
    /// Download a model by alias
    Pull { alias: String },
    /// Import a local GGUF file offline
    Import { path: String },
    /// List downloaded models
    List,
    /// Verify a downloaded model's integrity
    Verify { alias: String },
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
            Command::Cloud {
                command: Cloud::Check { profile },
            } => crate::cloud::check(&crate::config::Config::current()?, profile),
            Command::Web => crate::supervisor::web(),
            Command::Init => crate::doctor::cmd_init(),
            Command::Doctor => crate::doctor::cmd_doctor(),
            Command::Version => {
                println!("cozy {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
            Command::Model { command } => crate::cli_model::run(command),
            Command::Harness {
                workspace,
                model,
                prompt,
            } => crate::harness::cli::run(workspace.clone(), model.as_deref(), prompt),
            Command::Chat {
                mode,
                model,
                profile,
                explain_route,
                prompt,
            } => crate::chat::cmd_chat(
                mode,
                model.as_deref(),
                profile.as_deref(),
                *explain_route,
                prompt,
            ),
            Command::Serve { host, port } => crate::server::cmd_serve(host, *port),
        }
    }
}
