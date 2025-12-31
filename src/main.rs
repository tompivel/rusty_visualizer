use nannou::prelude::*;
use spectrum_analyzer::{
    FrequencyLimit, samples_fft_to_spectrum, scaling::divide_by_N, windows::hann_window,
};
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    nannou::app(model).update(update).run();
}

struct Model {
    audio_samples: Vec<f32>,
    sample_rate: u32,
    input_path: PathBuf,
    output_dir: PathBuf,
    samples_per_frame: usize,
    total_frames: usize,
    rendering_finished: bool,
    cooldown_frames: usize,

    // Historial de formas. Guardamos puntos y color RGBA
    shape_history: VecDeque<Vec<(Point2, Rgba)>>,
}

fn model(app: &App) -> Model {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        println!("Uso: ./rusty_visualizer <archivo_audio.wav>");
        std::process::exit(1);
    }
    let wav_path = PathBuf::from(&args[1]);

    println!("Cargando audio desde {:?}...", wav_path);
    let spec = hound::WavReader::open(&wav_path).unwrap().spec();

    let samples: Vec<f32> = match spec.bits_per_sample {
        16 => {
            let mut reader = hound::WavReader::open(&wav_path).unwrap();
            reader
                .samples::<i16>()
                .map(|s| s.unwrap() as f32 / i16::MAX as f32)
                .collect()
        }
        24 => {
            let mut reader = hound::WavReader::open(&wav_path).unwrap();
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / 8_388_608.0)
                .collect()
        }
        32 => {
            let mut reader = hound::WavReader::open(&wav_path).unwrap();
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / i32::MAX as f32)
                .collect()
        }
        _ => panic!("Bits no soportados"),
    };

    let mono_samples: Vec<f32> = if spec.channels == 2 {
        samples.chunks(2).map(|c| (c[0] + c[1]) / 2.0).collect()
    } else {
        samples
    };

    let fps = 60;
    let samples_per_frame = (spec.sample_rate as usize) / fps;
    let total_frames = mono_samples.len() / samples_per_frame;

    println!("Total Frames a renderizar: {}", total_frames);

    let output_dir = PathBuf::from("frames_temp");
    if output_dir.exists() {
        fs::remove_dir_all(&output_dir).unwrap();
    }
    fs::create_dir(&output_dir).unwrap();

    app.new_window().size(1280, 720).view(view).build().unwrap();

    Model {
        audio_samples: mono_samples,
        sample_rate: spec.sample_rate,
        input_path: wav_path,
        output_dir,
        samples_per_frame,
        total_frames,
        rendering_finished: false,
        cooldown_frames: 0,
        shape_history: VecDeque::with_capacity(30),
    }
}

fn update(app: &App, model: &mut Model, _update: Update) {
    if model.rendering_finished {
        model.cooldown_frames += 1;
        if model.cooldown_frames > 30 {
            println!("Compilando video...");
            compile_video(model);
            app.quit();
        }
        return;
    }

    let effective_frame = if app.elapsed_frames() > 10 {
        app.elapsed_frames() - 10
    } else {
        0
    };

    if effective_frame >= model.total_frames as u64 {
        model.rendering_finished = true;
        return;
    }

    let frame_idx = effective_frame as usize;
    let start_sample = frame_idx * model.samples_per_frame;
    let end_sample = start_sample + model.samples_per_frame;

    let mut current_shape = Vec::new();

    if end_sample < model.audio_samples.len() {
        let chunk = &model.audio_samples[start_sample..end_sample];
        let fft_size = 2048;
        let mut fft_input = vec![0.0; fft_size];

        for (i, sample) in chunk.iter().enumerate() {
            if i < fft_size {
                fft_input[i] = *sample;
            }
        }

        let hann = hann_window(&fft_input);
        if let Ok(spectrum) = samples_fft_to_spectrum(
            &hann,
            model.sample_rate,
            FrequencyLimit::Range(20., 4_000.),
            Some(&divide_by_N),
        ) {
            let t = frame_idx as f32 * 0.02;

            // CORRECCIÓN 1: Dejamos que Rust infiera el tipo con `Vec<_>`
            let data: Vec<_> = spectrum.data().iter().collect();
            let count = data.len();
            let total_points = 360;

            for i in 0..total_points {
                let spectrum_idx = if i < total_points / 2 {
                    map_range(i, 0, total_points / 2, 0, count)
                } else {
                    map_range(i, total_points / 2, total_points, count, 0)
                };

                let safe_idx = spectrum_idx.clamp(0, count - 1);

                // Accedemos al valor de frecuencia
                let val = data[safe_idx].1.val();

                let amp = val.powf(0.5) * 1200.0;
                let angle = map_range(i, 0, total_points, 0.0, std::f32::consts::PI * 2.0);

                let rot = angle + t;
                let wobble = (angle * 8.0 + t * 3.0).sin() * 20.0;
                let r = 100.0 + amp + wobble;

                let x = r * rot.cos();
                let y = r * rot.sin();

                let hue = (i as f32 / total_points as f32) + (t * 0.2);

                // CORRECCIÓN 2: Convertimos HSLA a RGBA explícitamente con `.into()`
                // El struct espera Rgba, pero hsla() devuelve Hsla.
                let color: Rgba = hsla(hue % 1.0, 0.9, 0.6, 1.0).into();

                current_shape.push((pt2(x, y), color));
            }
        }
    }

    if !current_shape.is_empty() {
        model.shape_history.push_front(current_shape);
    }

    if model.shape_history.len() > 25 {
        model.shape_history.pop_back();
    }
}

fn view(app: &App, model: &Model, frame: Frame) {
    if app.elapsed_frames() < 10 {
        return;
    }

    let draw = app.draw();
    draw.background().color(rgb(0.01, 0.01, 0.05));

    let center = app.window_rect().xy();

    for (i, layer_points) in model.shape_history.iter().enumerate().rev() {
        let depth_factor = i as f32 / model.shape_history.len() as f32;
        let scale_factor = 1.0 + (depth_factor * 3.0);
        let alpha = 1.0 - depth_factor;

        let mut transformed_points = Vec::new();

        for (pt, col) in layer_points {
            let scaled_pt = *pt * scale_factor;

            let twist_angle = depth_factor;
            let twisted_x = scaled_pt.x * twist_angle.cos() - scaled_pt.y * twist_angle.sin();
            let twisted_y = scaled_pt.x * twist_angle.sin() + scaled_pt.y * twist_angle.cos();

            // Aplicamos alpha al color RGBA existente
            let faded_color = rgba(col.red, col.green, col.blue, alpha);

            transformed_points.push((pt2(center.x + twisted_x, center.y + twisted_y), faded_color));
        }

        draw.polyline()
            .weight(4.0 * (1.0 - depth_factor) + 1.0)
            .join_round()
            .points_colored(transformed_points);
    }

    draw.to_frame(app, &frame).unwrap();

    let frame_idx = (app.elapsed_frames() - 10) as usize;
    let filename = format!("frame_{:05}.bmp", frame_idx);
    let path = model.output_dir.join(filename);
    app.main_window().capture_frame(path);
}

fn compile_video(model: &Model) {
    let file_stem = model.input_path.file_stem().unwrap().to_string_lossy();
    let output_filename = format!("{}_psychedelic.mp4", file_stem);
    let output_path = PathBuf::from(&output_filename);

    println!("Ejecutando FFmpeg...");

    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-framerate")
        .arg("60")
        .arg("-i")
        .arg(format!(
            "{}/frame_%05d.bmp",
            model.output_dir.to_string_lossy()
        ))
        .arg("-i")
        .arg(&model.input_path)
        .arg("-c:v")
        .arg("libx264")
        .arg("-pix_fmt")
        .arg("yuv420p")
        .arg("-shortest")
        .arg(output_path)
        .status()
        .expect("Falló ffmpeg");

    if status.success() {
        println!("¡Éxito! Limpiando...");
        fs::remove_dir_all(&model.output_dir).unwrap();
    }
}
