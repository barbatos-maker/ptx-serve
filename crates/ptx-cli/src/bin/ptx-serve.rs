//! Keep the original service executable name for existing deployments.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    ptx_cli::run()
}
