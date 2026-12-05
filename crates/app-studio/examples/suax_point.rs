//! Ejecuta el mismo kernel que Blender sobre el origen. Lee suax por stdin.
use anyhow::Result;
use engine_render::preview::{PREVIEW_BUDGET, PointPreview};
use std::io::{self, Read};

fn main() -> Result<()> {
    let mut source = String::new();
    io::stdin()
        .take(engine_wrangle::MAX_BYTES as u64 + 1)
        .read_to_string(&mut source)?;
    let kernel = engine_wrangle::compile(&source)?;
    let point = pollster::block_on(async {
        PointPreview::new(PREVIEW_BUDGET)
            .await?
            .run(&kernel, [0.; 3])
            .await
    })?;
    println!("{point:?}");
    Ok(())
}
