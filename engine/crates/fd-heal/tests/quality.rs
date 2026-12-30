//! Heal quality on synthetic film, judged by numbers (see `synthetic`).

mod synthetic;

use synthetic::{film, Scene, Shape, GRAINS};

/// The yardstick itself: the truth must score perfectly, and a flat fill
/// must be called out as having no grain, or no later number means much.
#[test]
fn score_accepts_the_truth_and_rejects_a_flat_fill() {
    for grain in GRAINS {
        let film = film(Scene::Ramp, Shape::Blob, grain);
        let perfect = film.score(&film.truth);
        assert!(perfect.tone_error < 1e-6, "{perfect:?}");
        assert!((perfect.sigma - 1.0).abs() < 1e-3, "{perfect:?}");
        assert!(perfect.lag1.abs() < 1e-3, "{perfect:?}");

        let mut flat = film.truth.clone();
        for (px, (tone, &m)) in flat.iter_mut().zip(film.tone.iter().zip(&film.mask)) {
            if m {
                *px = *tone;
            }
        }
        assert!(film.score(&flat).sigma < 0.05);
    }
}
