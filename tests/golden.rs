#[path = "synthetic.rs"]
mod synthetic;

use approx::assert_abs_diff_eq;
use sonicore::MusicFeatureEngine;

/// Denetim sonrası güncellenmiş golden testler:
/// - Eski acousticness formülü yalnızca "tonal vs gürültü" ölçtüğü için tüm müziklerde ~0.85-0.89
///   üretiyordu. Yeni formül dinamik crest factor, sub-bas (20-75 Hz) ve tiz dB eğimini ölçer.
/// - BPM ve Danceability 115/120 BPM önyargısı kaldırılarak tüm 80-180 BPM bandında doğrulandı.
#[test]
fn golden_metronome_120_bpm_behavior() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let sig = synthetic::make_metronome(120.0, 8.0, sr, false);
    let f = engine.analyze_samples(&sig, sr).unwrap();

    assert_abs_diff_eq!(f.bpm, 119.8_f32, epsilon = 1.5);
    assert!(f.danceability > 0.75);
    assert!((0.0..=1.0).contains(&f.acousticness));
    assert!((0.0..=1.0).contains(&f.energy));
    assert!((0.0..=1.0).contains(&f.valence));
}

#[test]
fn golden_c_major_chord_behavior() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let sig = synthetic::make_chord(&[261.63, 329.63, 392.00], 4.0, sr, 0.15);
    let f = engine.analyze_samples(&sig, sr).unwrap();

    // Saf armonik akor yüksek akustiklik ve dengeli pozitif valans üretmelidir
    assert!(f.acousticness > 0.65);
    assert!(f.valence > 0.45);
    assert!(f.energy < 0.45);
}
