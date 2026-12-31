import cv2
import numpy as np
import pytest
from PIL import Image

from actionmeshv2.video import load_frames, preprocess_frames


@pytest.mark.parametrize(("width", "height"), [(7, 4), (4, 7), (8, 4), (7, 7)])
def test_shared_crop_is_square_and_preserves_motion(width, height):
    frames = []
    for x, y in [(2, 2), (4, 4)]:
        frame = Image.new("RGBA", (32, 32))
        frame.paste((255, 0, 0, 255), (x, y, x + width, y + height))
        frames.append(frame)

    cropped = preprocess_frames(frames, lambda frame: frame, padding=0.25)
    side = max(width, height) + 2
    output_side = side + 2 * int(side * 0.25)
    assert [frame.size for frame in cropped] == [(output_side, output_side)] * 2
    boxes = [frame.getchannel("A").getbbox() for frame in cropped]
    assert boxes[1] == tuple(edge + 2 for edge in boxes[0])


@pytest.fixture
def frame_sources(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    video = tmp_path / "frames.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (16, 16)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer unavailable")
    try:
        for index in range(6):
            gray = 25 * index
            writer.write(np.full((16, 16, 3), gray, dtype=np.uint8))
            Image.new("RGB", (16, 16), (gray,) * 3).save(folder / f"{index}.png")
    finally:
        writer.release()
    return [str(folder), str(video)]


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("start_frame", -1, "nonnegative"),
        ("stride", -1, "positive"),
        ("stride", 0, "positive"),
        ("max_frames", 0, "positive"),
        ("max_frames", -1, "positive"),
    ],
)
def test_invalid_frame_options_are_rejected_for_both_sources(
    frame_sources, option, value, message
):
    for source in frame_sources:
        with pytest.raises(ValueError, match=f"{option} must be {message}"):
            load_frames(source, **{option: value})


def test_frame_selection_agrees_for_folder_and_video(frame_sources):
    for source in frame_sources:
        frames = load_frames(source, start_frame=1, stride=2, max_frames=2)
        assert [round(frame.getpixel((0, 0))[0] / 25) for frame in frames] == [1, 3]
