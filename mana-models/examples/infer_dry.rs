use mana_core::Device;
use mana_models::{ManaSession, ModelRegistry};

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let models_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");

    let registry = ModelRegistry::discover(&models_dir)?;

    let model_name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "yolo11s-pose".into());
    println!("Loading model: {model_name}");

    let entry = registry
        .get(&model_name)
        .ok_or_else(|| anyhow::anyhow!("model '{model_name}' not found in registry"))?;

    println!("  file: {}", entry.xml_path.display());
    println!("  task: {:?}", entry.metadata.task);
    println!("  imgsz: {:?}", entry.metadata.imgsz);
    println!("  half: {}", entry.metadata.half);

    let mut session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        Device::Cpu,
        entry.metadata.clone(),
        0,
    )?;

    println!("  input name: {:?}", session.input_name());
    println!("  output name: {:?}", session.output_name());

    // Dry-run inference with a zero tensor
    let (h, w) = (session.imgsz.h, session.imgsz.w);
    let num_elements = (1 * 3 * h * w) as usize;
    let input = vec![0.0f32; num_elements];

    let tensor = session.create_input_tensor(&input, 1)?;
    let output = session.infer(&tensor)?;
    let output_size = output.get_size()?;

    println!("  inference ok — output elements: {output_size}");

    // Show output shape
    let shape = output.get_shape()?;
    let dims = shape.get_dimensions();
    print!("  output shape: [");
    for (i, d) in dims.iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{d}");
    }
    println!("]");

    Ok(())
}
