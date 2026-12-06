// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Feature-independent tests for [`FftSize`] and [`FftError`].

use rtfft::{FftError, FftSize};

const fn assert_send_sync_copy<T: Send + Sync + Copy + Clone>() {}

#[test]
fn fft_size_and_error_work_without_any_feature() {
    assert_send_sync_copy::<FftSize>();
    assert_send_sync_copy::<FftError>();

    assert_eq!(FftSize::ALL.len(), 9);
    for (idx, &size) in FftSize::ALL.iter().enumerate() {
        let expected_len = 64usize << idx;
        assert_eq!(size.len(), expected_len);
        assert!(!size.is_empty());
        assert_eq!(size.half_len(), expected_len / 2);
        assert_eq!(size.bins(), expected_len / 2 + 1);
        assert_eq!(size.scratch_len(), expected_len);
        assert_eq!(size.log2(), 6 + idx as u32);
        assert_eq!(FftSize::from_len(expected_len), Ok(size));
    }

    assert_eq!(
        FftSize::from_len(32),
        Err(FftError::UnsupportedSize { size: 32 })
    );
    assert_eq!(
        FftSize::from_len(32768),
        Err(FftError::UnsupportedSize { size: 32768 })
    );
    assert!(!format!("{}", FftError::InvalidStep).is_empty());
    assert!(!format!("{}", FftError::BackendUnavailable).is_empty());
    assert!(
        !format!(
            "{}",
            FftError::ScratchTooSmall {
                required: 128,
                provided: 64
            }
        )
        .is_empty()
    );
}
