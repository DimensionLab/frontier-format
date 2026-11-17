// SPDX-License-Identifier: Apache-2.0
//! A scalar surrogate as plain numbers, and its evaluation.
//!
//! Tabular studies write every fitted candidate as `<family>.model.json`. This is the
//! same arithmetic as the Python reference and the C inside the exported FMU, so a client
//! can answer "what if" questions without a round trip to a model server.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct PortableModel {
    pub family: String,
    pub input_mean: Vec<f64>,
    pub input_scale: Vec<f64>,
    pub output_mean: Vec<f64>,
    pub output_scale: Vec<f64>,
    /// `"log"`: the inputs are replaced by their natural logarithms before scaling.
    #[serde(default)]
    pub input_transform: Option<String>,
    /// `"log"`: the scaled answer is the logarithm of the outputs.
    #[serde(default)]
    pub output_transform: Option<String>,
    #[serde(flatten)]
    pub kind: Kind,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Kind {
    /// `y_k = exp(log_constant_k + sum_j exponents_k[j] * ln x_j)`
    Power {
        exponents: Vec<Vec<f64>>,
        log_constant: Vec<f64>,
    },
    /// `y = intercept + coefficients . monomials(z)`
    Quadratic {
        powers: Vec<Vec<u32>>,
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
    },
    /// `y_k = bias_k + sum_i weights_k[i] * exp(-gamma_k * |z - centers_k[i]|^2)`
    Kernel { terms: Vec<KernelTerm> },
    /// Fully connected layers with `tanh` between them.
    Network { layers: Vec<Layer> },
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct KernelTerm {
    pub centers: Vec<Vec<f64>>,
    pub weights: Vec<f64>,
    pub gamma: f64,
    pub bias: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Layer {
    pub weights: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
}

impl PortableModel {
    pub fn inputs(&self) -> usize {
        self.input_mean.len()
    }

    pub fn outputs(&self) -> usize {
        self.output_mean.len()
    }

    /// Physical outputs for one row of physical inputs. `None` when `x` has the wrong
    /// length or the description is inconsistent.
    pub fn evaluate(&self, x: &[f64]) -> Option<Vec<f64>> {
        if x.len() != self.inputs() || self.input_scale.len() != x.len() {
            return None;
        }
        let log_in = self.input_transform.as_deref() == Some("log");
        let log_out = self.output_transform.as_deref() == Some("log");
        let z: Vec<f64> = x
            .iter()
            .zip(&self.input_mean)
            .zip(&self.input_scale)
            .map(|((x, mean), scale)| (if log_in { x.ln() } else { *x } - mean) / scale)
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let y: Vec<f64> = match &self.kind {
            Kind::Power {
                exponents,
                log_constant,
            } => {
                let logs: Vec<f64> = z.iter().map(|v| v.ln()).collect();
                exponents
                    .iter()
                    .zip(log_constant)
                    .map(|(row, constant)| (constant + dot(row, &logs)).exp())
                    .collect()
            }
            Kind::Quadratic {
                powers,
                coefficients,
                intercept,
            } => {
                let monomials: Vec<f64> = powers
                    .iter()
                    .map(|row| row.iter().zip(&z).map(|(p, v)| v.powi(*p as i32)).product())
                    .collect();
                coefficients
                    .iter()
                    .zip(intercept)
                    .map(|(row, b)| b + dot(row, &monomials))
                    .collect()
            }
            Kind::Kernel { terms } => terms
                .iter()
                .map(|term| {
                    term.bias
                        + term
                            .centers
                            .iter()
                            .zip(&term.weights)
                            .map(|(center, weight)| {
                                let distance: f64 =
                                    center.iter().zip(&z).map(|(c, v)| (v - c) * (v - c)).sum();
                                weight * (-term.gamma * distance).exp()
                            })
                            .sum::<f64>()
                })
                .collect(),
            Kind::Network { layers } => {
                let mut a = z;
                for (i, layer) in layers.iter().enumerate() {
                    let last = i + 1 == layers.len();
                    a = layer
                        .weights
                        .iter()
                        .zip(&layer.bias)
                        .map(|(row, b)| {
                            let v = b + dot(row, &a);
                            if last { v } else { v.tanh() }
                        })
                        .collect();
                }
                a
            }
        };
        if y.len() != self.outputs() || self.output_scale.len() != y.len() {
            return None;
        }
        Some(
            y.iter()
                .zip(&self.output_scale)
                .zip(&self.output_mean)
                .map(|((y, scale), mean)| {
                    let v = y * scale + mean;
                    if log_out { v.exp() } else { v }
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Models and expected outputs written by the Python reference implementation of the
    /// same arithmetic; its tests regenerate the file and check it still holds.
    #[test]
    fn every_kind_matches_the_python_reference() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/portable-models.json")).unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        let mut kinds = std::collections::BTreeSet::new();
        for case in cases {
            let model: PortableModel = serde_json::from_value(case["model"].clone()).unwrap();
            kinds.insert(case["model"]["kind"].as_str().unwrap().to_string());
            for (x, want) in case["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["outputs"].as_array().unwrap())
            {
                let x: Vec<f64> = serde_json::from_value(x.clone()).unwrap();
                let want: Vec<f64> = serde_json::from_value(want.clone()).unwrap();
                let got = model.evaluate(&x).unwrap();
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= 1e-9 * w.abs().max(1.0),
                        "{}: {g} != {w}",
                        model.family
                    );
                }
            }
            assert_eq!(model.evaluate(&[1.0]), None, "wrong input length");
        }
        assert_eq!(
            kinds.into_iter().collect::<Vec<_>>(),
            ["kernel", "network", "power", "quadratic"]
        );
        // the families fitted between logarithms are among the cases
        assert!(
            cases
                .iter()
                .any(|c| c["model"]["output_transform"] == "log")
        );
    }
}
