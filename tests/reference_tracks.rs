//! Gerçek Şarkı Referans Doğrulama Altyapısı
//!
//! ÖNEMLİ: Bu dosyadaki referans değerler, kullanıcı tarafından sağlanan harici katalog/API
//! özetlerinden alınmıştır ve telif hakları nedeniyle ses dosyaları depoya dahil edilmemiştir.
//! Yerel `test_audio/` klasörü boş olduğunda bu test gerçek doğrulama yapmış sayılmaz;
//! yalnızca kaç parçanın atlandığını açıkça raporlar.
//!
//! Geniş toleranslar (`±0.25` acousticness, `±5.0` BPM + oktav) doğruluk kanıtı değildir;
//! yalnızca farklı tanım ve prodüksiyon ölçekleri için kaba tutarlılık sınırıdır.
//! Sentetik DSP testleri `tests/integration.rs` ve `tests/golden.rs` içinde ayrı tutulmuştur.

use sonicore::MusicFeatureEngine;
use std::path::Path;

struct ReferenceTrack {
    filename: &'static str,
    ref_acousticness: f32,
    ref_bpm: f32,
    source: &'static str,
    label_method: &'static str,
    value_type: &'static str,
    tolerance_rationale: &'static str,
}

const REFERENCE_TRACKS: &[ReferenceTrack] = &[
    ReferenceTrack {
        filename: "sebebi_yar.mp3",
        ref_acousticness: 0.24,
        ref_bpm: 120.0,
        source: "Harici katalog referansı (kullanıcı bildirimi; yerel ses olmadan doğrulanmadı)",
        label_method: "Üçüncü taraf müzik özelliği özeti",
        value_type: "Yaklaşık akustiklik skoru [0,1] ve metrik tempo (BPM)",
        tolerance_rationale:
            "Acousticness ±0.25 (farklı ölçek/prodüksiyon tanımı); BPM ±5.0 + 2x/0.5x oktav",
    },
    ReferenceTrack {
        filename: "dagiliyorum_olaysiz.mp3",
        ref_acousticness: 0.31,
        ref_bpm: 120.0,
        source: "Harici katalog referansı (kullanıcı bildirimi; yerel ses olmadan doğrulanmadı)",
        label_method: "Üçüncü taraf müzik özelliği özeti",
        value_type: "Yaklaşık akustiklik skoru [0,1] ve metrik tempo (BPM)",
        tolerance_rationale:
            "Acousticness ±0.25 (farklı ölçek/prodüksiyon tanımı); BPM ±5.0 + 2x/0.5x oktav",
    },
    ReferenceTrack {
        filename: "ha_leylim.mp3",
        ref_acousticness: 0.28,
        ref_bpm: 179.0,
        source: "Harici katalog referansı (kullanıcı bildirimi; yerel ses olmadan doğrulanmadı)",
        label_method: "Üçüncü taraf müzik özelliği özeti",
        value_type: "Yaklaşık akustiklik skoru [0,1] ve metrik tempo (BPM)",
        tolerance_rationale:
            "Acousticness ±0.25 (farklı ölçek/prodüksiyon tanımı); BPM ±5.0 + 2x/0.5x oktav",
    },
    ReferenceTrack {
        filename: "umrumdisi.mp3",
        ref_acousticness: 0.18,
        ref_bpm: 120.0,
        source: "Harici katalog referansı (kullanıcı bildirimi; yerel ses olmadan doğrulanmadı)",
        label_method: "Üçüncü taraf müzik özelliği özeti",
        value_type: "Yaklaşık akustiklik skoru [0,1] ve metrik tempo (BPM)",
        tolerance_rationale:
            "Acousticness ±0.25 (farklı ölçek/prodüksiyon tanımı); BPM ±5.0 + 2x/0.5x oktav",
    },
];

fn bpm_matches_with_octave(est: f32, target: f32, tol: f32) -> bool {
    (est - target).abs() <= tol
        || (est * 2.0 - target).abs() <= tol
        || (est * 0.5 - target).abs() <= tol
}

#[test]
fn validate_local_reference_tracks_if_present() {
    let engine = MusicFeatureEngine::new();
    let base = Path::new("test_audio");
    let mut executed = 0usize;
    let mut skipped = 0usize;

    for track in REFERENCE_TRACKS {
        let p = base.join(track.filename);
        if !p.exists() {
            skipped += 1;
            continue;
        }
        executed += 1;
        let f = engine
            .analyze_path(&p)
            .expect("reference track decode failed");
        println!(
            "[{} | {} | {}] {} -> est_ac={:.4} (ref={:.2}), est_bpm={:.2} (ref={:.2}) [tol: {}]",
            track.source,
            track.label_method,
            track.value_type,
            track.filename,
            f.acousticness,
            track.ref_acousticness,
            f.bpm,
            track.ref_bpm,
            track.tolerance_rationale
        );
        assert!(
            (f.acousticness - track.ref_acousticness).abs() <= 0.25,
            "Acousticness sapması yüksek: {}",
            track.filename
        );
        assert!(
            bpm_matches_with_octave(f.bpm, track.ref_bpm, 5.0),
            "BPM (oktav dahil) uyuşmadı: {}",
            track.filename
        );
    }

    if executed == 0 {
        println!(
            "ATLANDI: test_audio/ altında gerçek ses dosyası bulunamadı ({skipped}/{} parça atlandı; gerçek müzik doğrulaması yapılmadı; geniş toleranslar doğruluk kanıtı değildir).",
            REFERENCE_TRACKS.len()
        );
    }
}
