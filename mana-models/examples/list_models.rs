use mana_models::ModelRegistry;

fn main() -> anyhow::Result<()> {
    let models_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");

    if !models_dir.exists() {
        anyhow::bail!("models directory not found at {}", models_dir.display());
    }

    let registry = ModelRegistry::discover(&models_dir)?;

    println!("Discovered {} model variants:\n", registry.list().len());
    for entry in registry.list() {
        println!(
            "  {:<25} {:<6} task={:<8} imgsz={}x{}  classes={}  half={}",
            entry.name,
            entry.precision,
            entry.metadata.task.to_string(),
            entry.metadata.imgsz.h,
            entry.metadata.imgsz.w,
            entry.metadata.names.len(),
            entry.metadata.half,
        );
    }

    Ok(())
}
