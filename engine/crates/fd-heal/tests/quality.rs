//! Heal quality on synthetic film, judged by numbers (see `synthetic`).

mod synthetic;

use fd_heal::heal;
use synthetic::{film, pixels, Film, Scene, Shape, GRAINS};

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

fn healed(film: &Film) -> Vec<[f32; 3]> {
    let mut img = film.damaged();
    heal(&mut img, &film.mask, None).unwrap();
    pixels(&img)
}

/// Grain in a fill must have the strength, the size and the colour of the
/// film's own.
#[test]
fn filled_grain_matches_the_film() {
    for scene in [Scene::Ramp, Scene::Colour] {
        for shape in [Shape::Speck, Shape::Hair, Shape::Scratch, Shape::Blob] {
            for grain in GRAINS {
                let film = film(scene, shape, grain);
                let s = film.score(&healed(&film));
                let case = format!("{scene:?} {shape:?} {grain}px: {s:?}");
                assert!((0.85..1.15).contains(&s.sigma), "strength, {case}");
                assert!((0.85..1.2).contains(&s.step), "seam, {case}");
                assert!(s.lag1.abs() < 0.2, "size, {case}");
                assert!(s.channels.abs() < 0.05, "colour, {case}");
            }
        }
    }
}

#[test]
fn an_edge_carries_on_through_a_fill() {
    for shape in [Shape::Speck, Shape::Hair, Shape::Blob] {
        let film = film(Scene::Edge, shape, 3);
        let s = film.score(&healed(&film));
        assert!(s.tone_error < 0.03, "{shape:?}: {s:?}");
        assert!(s.sigma < 1.25, "{shape:?}: {s:?}");
    }
}

#[test]
fn neutral_film_stays_neutral_and_healing_is_repeatable() {
    let film = film(Scene::Edge, Shape::Hair, 3);
    let first = healed(&film);
    assert!(first.iter().all(|px| px[0] == px[1] && px[1] == px[2]));
    assert_eq!(first, healed(&film));
}
