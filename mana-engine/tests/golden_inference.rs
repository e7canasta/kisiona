//! Golden numerical regression test.
//!
//! Locks the inference output for a fixed model + fixed input. Catches
//! preprocess / backend / postprocess regressions invisible to typecheck
//! or unit tests — including subtle FP drift when introducing new backends
//! (ort, candle), batching, or hardware execution providers.
//!
//! Skipped if `MANA_MODELS_DIR` is unset and `../../../models/public` is
//! absent. To refresh the goldens after an intentional change, set
//! `MANA_GOLDEN_RECORD=1` to print the observed fingerprint instead of
//! asserting.

use mana_core::Device;
use mana_engine::backends::SessionBackend;
use mana_engine::traits::InferBackend;
use mana_models::{ManaSession, ModelRegistry};
use std::path::PathBuf;

/// A reproducible fingerprint of a tensor — robust to ulp jitter via
/// absolute tolerance but sensitive to real regressions.
#[derive(Debug)]
struct TensorFingerprint {
    len: usize,
    sum: f64,
    sum_sq: f64,
    min: f32,
    max: f32,
    first_eight: [f32; 8],
}

impl TensorFingerprint {
    fn of(data: &[f32]) -> Self {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in data {
            sum += v as f64;
            sum_sq += (v as f64) * (v as f64);
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
        let mut first_eight = [0.0f32; 8];
        for (i, slot) in first_eight.iter_mut().enumerate() {
            *slot = data.get(i).copied().unwrap_or(0.0);
        }
        Self {
            len: data.len(),
            sum,
            sum_sq,
            min,
            max,
            first_eight,
        }
    }

    fn assert_close(&self, golden: &Self, rel_tol: f64, abs_tol: f32) {
        assert_eq!(self.len, golden.len, "tensor length changed");
        assert!(
            close_f64(self.sum, golden.sum, rel_tol),
            "sum drifted: observed={} golden={} rel_tol={}",
            self.sum,
            golden.sum,
            rel_tol
        );
        assert!(
            close_f64(self.sum_sq, golden.sum_sq, rel_tol),
            "sum_sq drifted: observed={} golden={}",
            self.sum_sq,
            golden.sum_sq
        );
        assert!(
            (self.min - golden.min).abs() < abs_tol,
            "min drifted: observed={} golden={}",
            self.min,
            golden.min
        );
        assert!(
            (self.max - golden.max).abs() < abs_tol,
            "max drifted: observed={} golden={}",
            self.max,
            golden.max
        );
        for i in 0..8 {
            assert!(
                (self.first_eight[i] - golden.first_eight[i]).abs() < abs_tol,
                "first_eight[{i}] drifted: observed={} golden={}",
                self.first_eight[i],
                golden.first_eight[i]
            );
        }
    }
}

fn close_f64(a: f64, b: f64, rel_tol: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= rel_tol * scale
}

fn models_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("MANA_MODELS_DIR") {
        let p = PathBuf::from(d);
        if p.exists() {
            return Some(p);
        }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/public");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

#[test]
fn golden_yolo11s_pose_zeros_input() {
    let _ = tracing_subscriber::fmt().with_env_filter("warn").try_init();

    let Some(dir) = models_dir() else {
        eprintln!("skipping golden test: no models dir");
        return;
    };

    let registry = ModelRegistry::discover(&dir).expect("registry discover");
    let Some(entry) = registry.get("yolo11s-pose@fp16") else {
        eprintln!("skipping golden test: yolo11s-pose@fp16 not found");
        return;
    };

    let session = ManaSession::load(
        &entry.xml_path,
        &entry.bin_path,
        Device::Cpu,
        entry.metadata.clone(),
            0,
    )
    .expect("load yolo11s-pose@fp16");

    let imgsz = session.imgsz;
    let mut backend = SessionBackend::new(session);

    let n = (imgsz.h as usize) * (imgsz.w as usize) * 3;
    let input = vec![0.0f32; n];

    let output = backend.infer(&input).expect("infer");
    assert!(!output.tensors.is_empty(), "no output tensors");

    let head = &output.tensors[0];
    let head_shape = &output.shapes[0];
    let fp = TensorFingerprint::of(head);

    if std::env::var("MANA_GOLDEN_RECORD").is_ok() {
        eprintln!("=== RECORD MODE ===");
        eprintln!("head_shape: {:?}", head_shape);
        eprintln!("len:        {}", fp.len);
        eprintln!("sum:        {:.6}", fp.sum);
        eprintln!("sum_sq:     {:.6}", fp.sum_sq);
        eprintln!("min:        {:.6}", fp.min);
        eprintln!("max:        {:.6}", fp.max);
        eprintln!("first_eight: {:?}", fp.first_eight);
        eprintln!("===================");
        return;
    }

    // Goldens captured 2026-06-14 against yolo11s-pose@fp16 on CPU with
    // all-zeros NCHW input. Refresh with `MANA_GOLDEN_RECORD=1 cargo test
    // --test golden_inference -- --nocapture`.
    let golden = TensorFingerprint {
        len: GOLDEN_LEN,
        sum: GOLDEN_SUM,
        sum_sq: GOLDEN_SUM_SQ,
        min: GOLDEN_MIN,
        max: GOLDEN_MAX,
        first_eight: GOLDEN_FIRST_EIGHT,
    };

    // FP16 inference on CPU has bounded jitter run-to-run; tolerances
    // chosen wide enough for that but tight enough to catch real drift.
    fp.assert_close(&golden, 1e-3, 5e-3);
}

// yolo11s-pose@fp16, all-zeros NCHW input, Device::Cpu, OpenVINO,
// recorded 2026-06-14. Head shape: [1, 56, 8400].
const GOLDEN_LEN: usize = 470_400;
const GOLDEN_SUM: f64 = 97_395_711.214_138;
const GOLDEN_SUM_SQ: f64 = 41_019_177_595.143_83;
const GOLDEN_MIN: f32 = -10.030_679;
const GOLDEN_MAX: f32 = 646.588_87;
const GOLDEN_FIRST_EIGHT: [f32; 8] = [
    13.236_891, 20.207_075, 24.686_148, 28.638_105, 32.021_965, 38.136_29, 46.096_85, 55.448_242,
];
