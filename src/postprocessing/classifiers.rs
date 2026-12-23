//! CPU evaluation of the official PaddleX portable tree model packages.
//! Model format follows PaddleX 3.8 portable_trees.py (Apache-2.0).
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

struct Tensors {
    bytes: Vec<u8>,
    header: Value,
    offset: usize,
}
impl Tensors {
    fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        ensure!(bytes.len() >= 8, "Invalid tensor header");
        let offset = 8 + usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
        ensure!(offset <= bytes.len(), "Invalid tensor header length");
        let header = serde_json::from_slice(&bytes[8..offset])?;
        Ok(Self {
            bytes,
            header,
            offset,
        })
    }
    fn data(&self, name: &str, dtype: &str, size: usize) -> Result<&[u8]> {
        let entry = &self.header[format!("model.{name}")];
        ensure!(
            entry["dtype"].as_str() == Some(dtype),
            "Wrong dtype for {name}"
        );
        let offsets = entry["data_offsets"]
            .as_array()
            .context("Missing tensor offsets")?;
        ensure!(offsets.len() == 2, "Invalid tensor offsets");
        let first = self
            .offset
            .checked_add(offsets[0].as_u64().context("Missing offset")? as usize)
            .context("Offset overflow")?;
        let last = self
            .offset
            .checked_add(offsets[1].as_u64().context("Missing offset")? as usize)
            .context("Offset overflow")?;
        let data = self
            .bytes
            .get(first..last)
            .context("Invalid tensor range")?;
        ensure!(data.len() % size == 0, "Unaligned tensor");
        Ok(data)
    }
    fn ints(&self, name: &str) -> Result<Vec<i32>> {
        Ok(self
            .data(name, "I32", 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    fn floats(&self, name: &str) -> Result<Vec<f64>> {
        Ok(self
            .data(name, "F64", 8)?
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    fn flags(&self, name: &str) -> Result<Vec<u8>> {
        Ok(self.data(name, "U8", 1)?.to_vec())
    }
}

enum Ensemble {
    Extra {
        roots: Vec<i32>,
        base: Vec<f64>,
        missing: Vec<u8>,
    },
    LightGbm {
        roots: Vec<i32>,
        offsets: Vec<i32>,
        leaves: Vec<i32>,
        flags: Vec<u8>,
        sigmoid: f64,
    },
}
pub struct Classifier {
    ensemble: Ensemble,
    feature: Vec<i32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    values: Vec<f64>,
    feature_count: usize,
}
impl Classifier {
    fn load(root: &Path, stem: &str) -> Result<Self> {
        let meta: Value = serde_json::from_slice(&fs::read(root.join(format!("{stem}.json")))?)?;
        ensure!(
            meta["format_version"] == 1,
            "Unsupported portable model format"
        );
        let m = &meta["models"]["model"];
        ensure!(
            m["classes"] == serde_json::json!([0, 1]),
            "Expected binary classifier"
        );
        let t = Tensors::load(&root.join(format!("{stem}.safetensors")))?;
        let feature_count = m["n_features"]
            .as_u64()
            .or_else(|| meta["extras"]["feature_count"].as_u64())
            .context("Missing feature count")? as usize;
        let ensemble = match m["kind"].as_str() {
            Some("extra") => {
                ensure!(m["outputs"] == 2, "Expected binary ExtraTrees");
                Ensemble::Extra {
                    roots: t.ints("roots")?,
                    base: t.floats("base")?,
                    missing: t.flags("missing_left")?,
                }
            }
            Some("lgbm_binary") => {
                ensure!(m["k"] == 1, "Expected binary LightGBM");
                Ensemble::LightGbm {
                    roots: t.ints("base")?,
                    offsets: t.ints("leafoff")?,
                    leaves: t.ints("nleaf")?,
                    flags: t.flags("decision_type")?,
                    sigmoid: m["sigmoid"].as_f64().context("Missing sigmoid")?,
                }
            }
            _ => anyhow::bail!("Unsupported classifier kind"),
        };
        let model = Self {
            ensemble,
            feature: t.ints("feature")?,
            threshold: t.floats("threshold")?,
            left: t.ints("left")?,
            right: t.ints("right")?,
            values: t.floats("leaf_values")?,
            feature_count,
        };
        let n = model.feature.len();
        ensure!(
            model.threshold.len() == n && model.left.len() == n && model.right.len() == n,
            "Invalid tree dimensions"
        );
        ensure!(
            model
                .feature
                .iter()
                .all(|&f| f < 0 || (f as usize) < feature_count),
            "Invalid feature index"
        );
        match &model.ensemble {
            Ensemble::Extra {
                roots,
                base,
                missing,
            } => {
                ensure!(
                    !roots.is_empty()
                        && base.len() == 2
                        && model.values.len() == 2 * n
                        && missing.len() == n,
                    "Invalid ExtraTrees dimensions"
                );
                ensure!(
                    roots.iter().all(|&r| r >= 0 && (r as usize) < n),
                    "Invalid tree root"
                );
                ensure!(
                    (0..n).all(|i| model.feature[i] < 0
                        || (model.left[i] >= 0
                            && model.right[i] >= 0
                            && (model.left[i] as usize) < n
                            && (model.right[i] as usize) < n)),
                    "Invalid tree branches"
                );
            }
            Ensemble::LightGbm {
                roots,
                offsets,
                leaves,
                flags,
                ..
            } => {
                ensure!(
                    roots.len() == offsets.len() && roots.len() == leaves.len() && flags.len() == n,
                    "Invalid LightGBM dimensions"
                );
                for ((&root, &offset), &count) in roots.iter().zip(offsets).zip(leaves) {
                    ensure!(
                        root >= 0
                            && offset >= 0
                            && count > 0
                            && root as usize + (count - 1) as usize <= n
                            && offset as usize + count as usize <= model.values.len(),
                        "Invalid LightGBM tree range"
                    );
                    for i in root as usize..root as usize + (count - 1) as usize {
                        ensure!(
                            [model.left[i], model.right[i]].iter().all(|&c| if c >= 0 {
                                c < count - 1
                            } else {
                                !c < count
                            }),
                            "Invalid LightGBM branch"
                        );
                    }
                }
            }
        }
        Ok(model)
    }

    pub fn probability(&self, features: &[f64]) -> f64 {
        assert_eq!(features.len(), self.feature_count);
        // All three Paddle feature generators emit float32 arrays.
        let x: Vec<_> = features.iter().map(|&v| v as f32 as f64).collect();
        match &self.ensemble {
            Ensemble::Extra {
                roots,
                base,
                missing,
            } => {
                let mut out = base[1];
                for &root in roots {
                    let mut i = root as usize;
                    while self.feature[i] >= 0 {
                        let v = x[self.feature[i] as usize];
                        let left = if v.is_nan() {
                            missing[i] != 0
                        } else {
                            v <= self.threshold[i]
                        };
                        i = if left { self.left[i] } else { self.right[i] } as usize;
                    }
                    out += self.values[i * 2 + 1];
                }
                out / roots.len() as f64
            }
            Ensemble::LightGbm {
                roots,
                offsets,
                leaves,
                flags,
                sigmoid,
            } => {
                let mut raw = 0.;
                for ((&root, &offset), &count) in roots.iter().zip(offsets).zip(leaves) {
                    let mut node = if count == 1 { -1 } else { 0 };
                    while node >= 0 {
                        let i = (root + node) as usize;
                        let mut v = x[self.feature[i] as usize];
                        if v.abs() <= 1e-35_f32 as f64 {
                            v = 0.;
                        }
                        let flag = flags[i];
                        let missing = (flag >> 2) & 3;
                        if v.is_nan() && missing != 2 {
                            v = 0.;
                        }
                        let default = (missing == 1 && v == 0.) || (missing == 2 && v.is_nan());
                        let go_left = if default {
                            flag & 2 != 0
                        } else {
                            v <= self.threshold[i]
                        };
                        node = if go_left { self.left[i] } else { self.right[i] };
                    }
                    raw += self.values[(offset + !node) as usize];
                }
                1. / (1. + (-sigmoid * raw).exp())
            }
        }
    }
}

pub struct ReconstructionClassifiers {
    pub table: Classifier,
    pub paragraph: Classifier,
    pub graphic: Classifier,
}
impl ReconstructionClassifiers {
    pub fn load(root: &Path) -> Result<Self> {
        let bundle: Value = serde_json::from_slice(&fs::read(root.join("bundle.json"))?)?;
        let fold = bundle["default_fold"].as_u64().unwrap_or(0);
        let open = |family: &str| {
            let dir = root.join(family);
            let stem = if dir.join("fold-final.json").is_file() {
                "fold-final".to_owned()
            } else {
                format!("fold-{fold}")
            };
            Classifier::load(&dir, &stem)
        };
        let result = Self {
            table: open("tables")?,
            paragraph: open("paragraph-runtime")?,
            graphic: open("graphic")?,
        };
        ensure!(
            result.table.feature_count == 147
                && result.paragraph.feature_count == 184
                && result.graphic.feature_count == 68,
            "Unexpected model feature schema"
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn official_portable_inference_parity() {
        let root = std::env::var_os("IRON_POSTPROCESS_MODELS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("models/PaddleOCR-VL-1.8-doc-postprocess-models")
            });
        if !root.exists() {
            eprintln!("Download the official classifier bundle to run the inference parity test.");
            return;
        }
        let models = ReconstructionClassifiers::load(&root).unwrap();
        // From PaddleX 3.8 PortableTreeClassifier.predict_proba, evaluated on
        // identical float32 feature vectors including missing values.
        for (model, expected) in [
            (
                &models.table,
                [0.40034649833661, 0.3999980285206971, 0.3513765547379773],
            ),
            (
                &models.paragraph,
                [0.1699369071649066, 0.20831787867613114, 0.29201542102294953],
            ),
            (
                &models.graphic,
                [0.1465371802160348, 0.3930146915231566, 0.05164680568345621],
            ),
        ] {
            let n = model.feature_count;
            let vectors = [
                vec![0.; n],
                (0..n).map(|i| ((i % 13) as f64 - 6.) / 7.).collect(),
                (0..n)
                    .map(|i| {
                        if i % 7 == 0 {
                            f64::NAN
                        } else {
                            (i % 17) as f64 / 11.
                        }
                    })
                    .collect(),
            ];
            for (vector, expected) in vectors.iter().zip(expected) {
                let actual = model.probability(vector);
                assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
            }
        }
    }
}
