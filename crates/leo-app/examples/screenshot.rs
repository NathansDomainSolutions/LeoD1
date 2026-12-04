//! Render the main window to a PNG without opening a window: egui lays the
//! frame out, and a small software rasterizer paints its triangles.
//!
//! cargo run --release -p leo-app --example screenshot -- out.png [synthetic] [manifold] [settings] [beat:N]
//!
//! Loads record 119 if present (else the synthetic patient, or with
//! `synthetic` always), then shows tab 1, or tab 2 with `manifold`.

use leo_app::app::{AppState, Tab};
use leo_app::gui::LeoApp;
use eframe::egui::{self, epaint::Primitive, Color32, ImageData, Pos2, Rect, TextureId};
use std::collections::HashMap;

const W: usize = 1480;
const H: usize = 920;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().unwrap_or_else(|| "leo.png".into());
    let rest: Vec<String> = args.collect();
    let mut state = AppState::new();
    if rest.iter().any(|a| a == "synthetic") {
        state.start_synthetic();
    } else {
        state.start_default();
    }
    state.wait_for_worker();
    if let Some(e) = &state.error {
        panic!("{e}");
    }
    state.settings_open = rest.iter().any(|a| a == "settings");
    if rest.iter().any(|a| a == "manifold") {
        state.tab = Tab::Manifold;
    }
    for n in rest.iter().filter_map(|a| a.strip_prefix("beat:")) {
        state.select(n.parse::<usize>().expect("beat number") - 1);
    }
    let mut app = LeoApp::from_state(state);
    let ctx = egui::Context::default();
    leo_app::theme::apply(&ctx);
    let mut textures: HashMap<TextureId, (usize, usize, Vec<Color32>)> = HashMap::new();
    let mut shapes = Vec::new();
    for frame in 0..4 {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(W as f32, H as f32))),
            time: Some(100.0 + frame as f64),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| app.draw(ui));
        let set = std::mem::take(&mut output.textures_delta.set);
        for (id, delta) in set.into_iter().flat_map(|(id, ds)| ds.into_iter().map(move |d| (id, d))) {
            let ImageData::Color(img) = delta.image;
            let [w, h] = img.size;
            match delta.pos {
                None => {
                    textures.insert(id, (w, h, img.pixels.clone()));
                }
                Some([x0, y0]) => {
                    let tex = textures.get_mut(&id).expect("partial update of a known texture");
                    for y in 0..h {
                        for x in 0..w {
                            tex.2[(y0 + y) * tex.0 + x0 + x] = img.pixels[y * w + x];
                        }
                    }
                }
            }
        }
        shapes = ctx.tessellate(std::mem::take(&mut output.shapes), output.pixels_per_point);
    }
    let mut px = vec![leo_app::theme::BG; W * H];
    for clipped in shapes {
        let Primitive::Mesh(mesh) = clipped.primitive else { continue };
        let tex = textures.get(&mesh.texture_id);
        let clip = clipped.clip_rect;
        for tri in mesh.indices.chunks_exact(3) {
            let v = [mesh.vertices[tri[0] as usize], mesh.vertices[tri[1] as usize], mesh.vertices[tri[2] as usize]];
            fill_triangle(&mut px, &v, clip, tex);
        }
    }
    let bytes: Vec<u8> = px.iter().flat_map(|c| [c.r(), c.g(), c.b(), 255]).collect();
    image::RgbaImage::from_raw(W as u32, H as u32, bytes).expect("size").save(&out).expect("write png");
    println!("wrote {out}");
}

/// Paint one triangle: barycentric interpolation of colour and texture
/// coordinates, premultiplied-alpha blending, clipped to `clip`.
fn fill_triangle(
    px: &mut [Color32],
    v: &[egui::epaint::Vertex; 3],
    clip: Rect,
    tex: Option<&(usize, usize, Vec<Color32>)>,
) {
    let (a, b, c) = (v[0].pos, v[1].pos, v[2].pos);
    let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if area.abs() < 1e-6 {
        return;
    }
    let x0 = a.x.min(b.x).min(c.x).max(clip.min.x).max(0.0).floor() as usize;
    let y0 = a.y.min(b.y).min(c.y).max(clip.min.y).max(0.0).floor() as usize;
    let x1 = (a.x.max(b.x).max(c.x).min(clip.max.x).ceil() as usize).min(W);
    let y1 = (a.y.max(b.y).max(c.y).min(clip.max.y).ceil() as usize).min(H);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
            let w0 = ((b.x - p.x) * (c.y - p.y) - (b.y - p.y) * (c.x - p.x)) / area;
            let w1 = ((c.x - p.x) * (a.y - p.y) - (c.y - p.y) * (a.x - p.x)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            let mix = |f: fn(&egui::epaint::Vertex) -> f32| w0 * f(&v[0]) + w1 * f(&v[1]) + w2 * f(&v[2]);
            let mut src = [
                mix(|v| v.color.r() as f32),
                mix(|v| v.color.g() as f32),
                mix(|v| v.color.b() as f32),
                mix(|v| v.color.a() as f32),
            ];
            if let Some((tw, th, tp)) = tex {
                let u = (mix(|v| v.uv.x) * *tw as f32) as usize;
                let t = (mix(|v| v.uv.y) * *th as f32) as usize;
                let s = tp[t.min(th - 1) * tw + u.min(tw - 1)];
                for (k, ch) in [s.r(), s.g(), s.b(), s.a()].into_iter().enumerate() {
                    src[k] *= ch as f32 / 255.0;
                }
            }
            let dst = &mut px[y * W + x];
            let keep = 1.0 - src[3] / 255.0;
            let blend = |s: f32, d: u8| (s + d as f32 * keep).round().clamp(0.0, 255.0) as u8;
            *dst = Color32::from_rgb(blend(src[0], dst.r()), blend(src[1], dst.g()), blend(src[2], dst.b()));
        }
    }
}
