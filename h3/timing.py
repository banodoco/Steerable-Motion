"""Exact MiniMax H3 continuation timing.

The Seitanism continuation graph preserves a 39-frame audiovisual prefix in
each sampled extension.  The model's raw video runs are ``5 + 17*k`` frames,
so the user-visible suffix is ``raw_frames - context_frames``.  Treating the
requested suffix duration as the raw run duration can therefore produce a
fully preserved, zero-generation latent.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Mapping


H3_FPS = 24
H3_FIRST_RUN_FRAMES = 5
H3_RUN_STRIDE_FRAMES = 17
H3_DEFAULT_CONTEXT_FRAMES = 39
H3_AV_CONTEXT_STRIDE_FRAMES = 51
# One 17-frame H3 run covers a singleton frame then four 4-frame groups, so the
# canonical video grid is 1,4,4,4,4 and a run of R = 5 + 17k frames carries
# Tv = 2 + 5k video latents.
H3_TEMPORAL_GROUP_PATTERN = (1, 4, 4, 4, 4)


class ContinuationTimingError(ValueError):
    """A continuation cannot be represented by the pinned H3 graph."""


def frame_index(seconds: Fraction | int | float | str, path: str, *, fps: int = H3_FPS) -> int:
    """Convert frame-aligned seconds to an integer frame index."""

    # Exact request times never pass through the legacy float projection used
    # by media coverage and v1 callers.
    if not isinstance(seconds, float):
        frame = Fraction(seconds) * fps
        if frame.denominator == 1:
            return frame.numerator
    else:
        frame = round(seconds * fps)
        if abs(frame / fps - seconds) <= 1e-6:
            return frame
    raise ContinuationTimingError(f"{path} must be aligned to the selected graph's {fps} fps frame grid")


def is_h3_run(frame_count: int) -> bool:
    return frame_count >= H3_FIRST_RUN_FRAMES and (frame_count - H3_FIRST_RUN_FRAMES) % H3_RUN_STRIDE_FRAMES == 0


def is_shared_av_context(frame_count: int) -> bool:
    return (
        frame_count >= H3_DEFAULT_CONTEXT_FRAMES
        and (frame_count - H3_DEFAULT_CONTEXT_FRAMES) % H3_AV_CONTEXT_STRIDE_FRAMES == 0
    )


def smallest_h3_run_at_least(frame_count: int) -> int:
    """Return the first native H3 video run at least ``frame_count`` long."""

    required = max(H3_FIRST_RUN_FRAMES, int(frame_count))
    steps = max(0, math.ceil((required - H3_FIRST_RUN_FRAMES) / H3_RUN_STRIDE_FRAMES))
    return H3_FIRST_RUN_FRAMES + steps * H3_RUN_STRIDE_FRAMES


def temporal_group_span(frame: int) -> tuple[int, int]:
    """Return the half-open canonical ``1,4,4,4,4`` group containing ``frame``."""

    if type(frame) is not int or frame < 0:
        raise ContinuationTimingError("a temporal group frame must be a non-negative integer")
    cycle, offset = divmod(frame, H3_RUN_STRIDE_FRAMES)
    if offset == 0:
        return cycle * H3_RUN_STRIDE_FRAMES, cycle * H3_RUN_STRIDE_FRAMES + 1
    first = cycle * H3_RUN_STRIDE_FRAMES + 1 + (offset - 1) // 4 * 4
    return first, first + 4


def temporal_group_index(frame: int) -> int:
    """Return the video-latent index of the canonical group containing ``frame``."""

    if type(frame) is not int or frame < 0:
        raise ContinuationTimingError("a temporal group frame must be a non-negative integer")
    cycle, offset = divmod(frame, H3_RUN_STRIDE_FRAMES)
    return cycle * len(H3_TEMPORAL_GROUP_PATTERN) + (0 if offset == 0 else 1 + (offset - 1) // 4)


def latent_frame_count(frame_count: int) -> int:
    """Return ``Tv = 2 + 5k`` video latents for a native H3 run of ``frame_count`` frames."""

    if not is_h3_run(frame_count):
        raise ContinuationTimingError(
            f"frame_count must be a native H3 run (5 + 17k frames); received {frame_count!r}"
        )
    return 2 + 5 * ((frame_count - H3_FIRST_RUN_FRAMES) // H3_RUN_STRIDE_FRAMES)


def temporal_groups(frame_count: int) -> list[tuple[int, int]]:
    """Return the canonical ``1,4,4,4,4`` half-open group spans covering one native H3 run."""

    groups: list[tuple[int, int]] = []
    for index in range(latent_frame_count(frame_count)):
        cycle, offset = divmod(index, len(H3_TEMPORAL_GROUP_PATTERN))
        first = cycle * H3_RUN_STRIDE_FRAMES + (0 if offset == 0 else 1 + (offset - 1) * 4)
        groups.append((first, first + H3_TEMPORAL_GROUP_PATTERN[offset]))
    return groups


def validate_loop_time_map(declaration: Mapping[str, Any], *,
                           frame_map: tuple[int, ...], arrangement: str,
                           path: str) -> tuple[int, ...]:
    """Check a loop against the arrangement chosen by the compiler.

    Both maps run from sampled-frame index to canvas-frame index. The caller
    supplies the expected map and arrangement from its existing lowering;
    this helper neither classifies a job nor chooses a different arrangement.
    """
    if not isinstance(declaration, Mapping):
        raise ValueError(f"{path}: loop declaration must be an object")
    length, declared_map = declaration.get('length'), declaration.get('time_map')
    if type(length) is not int or length < 1:
        raise ValueError(f"{path}: declared loop length must be a positive integer")
    if (not isinstance(declared_map, (list, tuple)) or not declared_map
            or any(type(frame) is not int or frame < 0 for frame in declared_map)):
        raise ValueError(f"{path}: declared loop time map must contain nonnegative integer frames")
    if length != len(declared_map):
        raise ValueError(f"{path}: declared loop length {length} differs from time-map length {len(declared_map)}")
    if not frame_map or any(type(frame) is not int or frame < 0 for frame in frame_map):
        raise ValueError(f"{path}: compiler time map must contain nonnegative integer frames")
    if not isinstance(arrangement, str) or not arrangement:
        raise ValueError(f"{path}: compiler arrangement must be named")
    if declaration.get('arrangement') != arrangement:
        raise ValueError(f"{path}: declared loop arrangement differs from compiler arrangement {arrangement!r}")
    if length != len(frame_map):
        raise ValueError(f"{path}: declared loop length {length} differs from compiler length {len(frame_map)}")
    if tuple(declared_map) != tuple(frame_map):
        raise ValueError(f"{path}: declared loop time map differs from compiler arrangement")
    return tuple(declared_map)


def convert_clock_parameter(value: Any, declaration: Mapping[str, Any], *,
                            canvas_frames: int, frame_map: tuple[int, ...],
                            path: str, kept_frames: tuple[int, ...] = (),
                            kept_audio_samples: tuple[tuple[int, int], ...] = ()) -> Any:
    """Convert a declared clip clock through sampled-frame → canvas-frame data.

    The map is explicit input, not a second arrangement classifier. A missing
    frame is unsampled, and repeated targets are ambiguous for a point. Keep
    exact rational request expressions until the final integer conversion.
    """
    from generation.request_v2 import _time_expression, resolve_time

    if type(canvas_frames) is not int or canvas_frames < 1:
        raise ValueError(f"{path}: canvas length must be a positive integer")
    if not frame_map or any(type(frame) is not int or frame < 0 for frame in frame_map):
        raise ValueError(f"{path}: sampled time map must contain nonnegative integer frames")
    if declaration.get('kept_policy') not in ('allow', 'refuse'):
        raise ValueError(f"{path}: unsupported kept-span policy")
    if declaration.get('unsampled_policy') != 'refuse':
        raise ValueError(f"{path}: unsupported unsampled-span policy; use refuse")
    if declaration.get('space', 'frames') not in ('frames', 'latent'):
        raise ValueError(f"{path}: unsupported mask time space")
    clock = declaration.get('clock')

    def mapped(frame: int, *, check_picture_ownership: bool = True) -> int:
        if check_picture_ownership and frame in kept_frames and declaration['kept_policy'] == 'refuse':
            raise ValueError(f"{path}: canvas frame {frame} is kept by exact ownership")
        matches = [index for index, target in enumerate(frame_map) if target == frame]
        if len(matches) != 1:
            reason = 'unsampled' if not matches else 'ambiguous in the sampled time map'
            raise ValueError(f"{path}: canvas frame {frame} is {reason}")
        return matches[0]

    def resolve(expression: Any, *, point: bool) -> int:
        return resolve_time(_time_expression(expression, path), clock=Fraction(H3_FPS),
                            end=canvas_frames, path=path, point=point)

    if clock == 'clip_time':
        return mapped(resolve(value, point=True))
    if clock in ('frame_range', 'mask_time'):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{path}: {clock} requires a half-open [start, end) pair")
        # Frame ranges use frame numbers; explicit unit objects remain typed.
        expressions = [item if isinstance(item, Mapping) or item == 'end' else {'frame': item}
                       for item in value]
        start, end = (resolve(expression, point=False) for expression in expressions)
        if end <= start:
            raise ValueError(f"{path}: interval end must follow its start")
        indices = [mapped(frame) for frame in range(start, end)]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError(f"{path}: interval is not contiguous in the sampled time map")
        if clock == 'mask_time' and declaration.get('space', 'frames') == 'latent':
            # H3 video chunks repeat 1,4,4,4,4 over every 17-frame block.
            def latent(frame: int) -> int:
                block, offset = divmod(frame, 17)
                return block * 5 + (0 if offset == 0 else 1 + (offset - 1) // 4)
            return [latent(indices[0]), latent(indices[-1]) + 1]
        return [indices[0], indices[-1] + 1]
    if clock == 'audio_time':
        sample = resolve_time(_time_expression(value, path), clock=Fraction(48000),
                              end=canvas_frames * 2000, path=path, point=True)
        if (declaration['kept_policy'] == 'refuse'
                and any(start <= sample < end for start, end in kept_audio_samples)):
            raise ValueError(f"{path}: audio sample {sample} is kept by exact ownership")
        frame, offset = divmod(sample, 2000)
        return mapped(frame, check_picture_ownership=False) * 2000 + offset
    if clock == 'denoising_progress':
        if isinstance(value, bool):
            raise ValueError(f"{path}: denoising progress must be between zero and one")
        progress = Fraction(str(value))
        if not 0 <= progress <= 1:
            raise ValueError(f"{path}: denoising progress must be between zero and one")
        return float(progress)
    if clock == 'block_depth':
        if type(value) is not int or value < 0:
            raise ValueError(f"{path}: block depth must be a nonnegative integer")
        return value
    raise ValueError(f"{path}: clock {clock!r} requires an explicit source or spatial map")


@dataclass(frozen=True)
class ContinuationTiming:
    fps: int
    source_frames: int
    requested_output_frames: int
    requested_new_frames: int
    context_frames: int
    raw_extension_frames: int
    generated_capacity_frames: int
    trim_tail_frames: int
    expected_graph_output_frames: int

    @property
    def workflow_duration(self) -> float:
        """Raw duration passed to the workflow's H3-length expression."""

        return self.raw_extension_frames / self.fps

    @property
    def requested_output_duration(self) -> float:
        return self.requested_output_frames / self.fps

    @property
    def expected_graph_output_duration(self) -> float:
        return self.expected_graph_output_frames / self.fps

    def to_dict(self) -> dict[str, int | float]:
        return {
            **asdict(self),
            "workflow_duration": self.workflow_duration,
            "requested_output_duration": self.requested_output_duration,
            "expected_graph_output_duration": self.expected_graph_output_duration,
        }


def plan_continuation(
    *,
    source_end: Fraction | int | float | str,
    output_duration: Fraction | int | float | str,
    context_frames: int = H3_DEFAULT_CONTEXT_FRAMES,
) -> ContinuationTiming:
    """Plan one full-timeline continuation for the pinned Seitanism graph."""

    context = int(context_frames)
    if not is_shared_av_context(context):
        raise ContinuationTimingError(
            "context_frames must be a shared H3 video/audio boundary (39, 90, 141, ...)"
        )
    source_frames = frame_index(source_end, "source.range[1]")
    if source_frames < context:
        raise ContinuationTimingError(
            f"continuation requires at least {context} source frames; received {source_frames}"
        )
    requested_output_frames = frame_index(output_duration, "output.duration")
    requested_new_frames = requested_output_frames - source_frames
    if requested_new_frames <= 0:
        raise ContinuationTimingError("continuation must request at least one net new frame")

    raw_extension_frames = smallest_h3_run_at_least(context + requested_new_frames)
    generated_capacity_frames = raw_extension_frames - context
    if generated_capacity_frames <= 0:
        raise ContinuationTimingError(
            "H3 extension would preserve its whole latent and generate zero new frames"
        )
    if generated_capacity_frames < requested_new_frames:
        raise ContinuationTimingError("H3 extension has insufficient net-new-frame capacity")
    trim_tail_frames = generated_capacity_frames - requested_new_frames
    return ContinuationTiming(
        fps=H3_FPS,
        source_frames=source_frames,
        requested_output_frames=requested_output_frames,
        requested_new_frames=requested_new_frames,
        context_frames=context,
        raw_extension_frames=raw_extension_frames,
        generated_capacity_frames=generated_capacity_frames,
        trim_tail_frames=trim_tail_frames,
        expected_graph_output_frames=source_frames + generated_capacity_frames,
    )


def plan_from_preparation(preparation: Mapping[str, Any]) -> ContinuationTiming | None:
    """Return timing for a continuation preparation, otherwise ``None``."""

    request = preparation.get("request")
    if not isinstance(request, Mapping) or request.get("operation") != "continue":
        return None
    source = request.get("source")
    output = request.get("output")
    if not isinstance(source, Mapping) or not isinstance(output, Mapping):
        raise ContinuationTimingError("continuation preparation is missing source/output timing")
    source_range = source.get("range")
    if not isinstance(source_range, (list, tuple)) or len(source_range) != 2:
        raise ContinuationTimingError("continuation preparation is missing source.range")
    if Fraction(str(source_range[0])) != 0:
        raise ContinuationTimingError("native continuation requires source.range to start at zero")
    if "duration" not in output:
        raise ContinuationTimingError("continuation preparation is missing output.duration")
    return plan_continuation(source_end=source_range[1], output_duration=output["duration"])


__all__ = [
    "ContinuationTiming",
    "ContinuationTimingError",
    "H3_DEFAULT_CONTEXT_FRAMES",
    "H3_FPS",
    "H3_TEMPORAL_GROUP_PATTERN",
    "frame_index",
    "is_h3_run",
    "is_shared_av_context",
    "latent_frame_count",
    "plan_continuation",
    "plan_from_preparation",
    "smallest_h3_run_at_least",
    "temporal_group_index",
    "temporal_group_span",
    "temporal_groups",
]
