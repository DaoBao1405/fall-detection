# Webcam observation quality runtime 2026-11-27

Uses the same fold-0 checkpoints and 0.5 fall threshold as 20261120.
Measured BODY15 quality is checked over capture time. Severe observation
loss resets unconfirmed action history; a new trusted 3.3-second sequence
is collected on recovery. Confirmed alerts survive temporary pose loss.
Unknown observation is not a no-fall classification.

See docs/WEBCAM_CHAT_LUONG_POSE.md for settings and limitations.
Rollback baseline: webcam_before_quality_20261127_145015.
No fall recall or false-alarm improvement on labeled webcam footage has
been measured by this software change alone.
