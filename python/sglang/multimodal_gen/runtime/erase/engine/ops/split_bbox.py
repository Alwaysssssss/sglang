# SPDX-License-Identifier: Apache-2.0
import ast
from typing import Any

import numpy as np
import pandas as pd

# --- 1. Configuration Parameters ---
# limit_w = 1700  # Width limit
# limit_h = 960  # Height limit
OVERLAP_FRAMES = 9  # Number of overlapping frames
NULL_BBOX = [0, 0, 0, 0]  # Representation for a null mask


def parse_bbox_string(
    bbox_str: str,
) -> list[Any]:  # List[Any] because of potential NumPy array
    """Safely parses the bbox string, returns List[List[int]] or List[List[np.ndarray]]"""
    try:
        return ast.literal_eval(bbox_str)
    except (ValueError, SyntaxError) as exc:
        raise ValueError("Invalid bounding box list") from exc


def check_limit(overall_bbox: list[int], limit_w: int, limit_h: int) -> bool:
    """Checks if overall_bbox exceeds the limits"""
    if overall_bbox == NULL_BBOX:
        return False

    width = overall_bbox[2] - overall_bbox[0]
    height = overall_bbox[3] - overall_bbox[1]

    return width > limit_w or height > limit_h


def get_mask_sequence(
    df: pd.DataFrame, mask_index: int, original_bbox_count: int
) -> pd.Series:
    """
    Extracts the complete sequence for the mask_index-th mask from the DataFrame.
    Note: If the original frame's mask list lengths are inconsistent, this might return an error
          or NULL_BBOX if not handled carefully in the inner function.
    """

    def get_single_mask(bbox_list_str: str) -> list[int]:
        bbox_list = parse_bbox_string(bbox_list_str)
        # return bbox_list
        if len(bbox_list) > mask_index:
            return bbox_list[mask_index]
        return NULL_BBOX  # Return NULL if this frame does not have this mask

    return df["bboxes"].apply(get_single_mask)


def split_single_mask_sequence(
    mask_sequence: pd.Series, limit_w: int, limit_h: int, overlap_frames: int
) -> list[tuple[int, int]]:

    # Get all frames (the complete frame index including NULL_BBOX)
    all_frames = mask_sequence.index.values
    if len(all_frames) == 0:
        return []

    max_frame = all_frames[-1]

    current_start_frame = all_frames[0]

    split_segments = []

    # Loop until the current starting frame exceeds the maximum frame
    while True:
        # 1. Skip NULL_BBOX at the current start frame and find the first non-null frame

        # Find the index in all_frames corresponding to current_start_frame
        try:
            start_idx_in_all_frames = np.where(all_frames == current_start_frame)[0][0]
        except IndexError:
            # If current_start_frame is not found, it's likely max_frame has been passed
            break

        found_start_frame = False

        # Look for the first non-NULL bbox from the current starting point
        for i in range(start_idx_in_all_frames, len(all_frames)):
            frame = all_frames[i]
            bbox = mask_sequence.loc[frame]
            if bbox != NULL_BBOX:
                current_start_frame = frame
                found_start_frame = True
                break

        if not found_start_frame:
            # All remaining frames are NULL_BBOX
            break

        accumulated_bbox = mask_sequence.loc[current_start_frame]
        segment_end_frame = current_start_frame

        # 2. Greedily search backward for the end frame
        start_idx_in_all_frames = np.where(all_frames == current_start_frame)[0][0]

        for i in range(start_idx_in_all_frames + 1, len(all_frames)):
            next_frame = all_frames[i]
            next_bbox = mask_sequence.loc[next_frame]

            if next_bbox == NULL_BBOX:
                # NULL mask doesn't affect accumulated bounds, update segment end frame and continue
                segment_end_frame = next_frame
                continue

            # --- Accumulation logic (only happens on non-NULL BBOX) ---

            # If accumulated_bbox is None, it means the sequence started with NULLs,
            # which is handled above, but as a safeguard:
            if accumulated_bbox == NULL_BBOX:
                accumulated_bbox = next_bbox
                segment_end_frame = next_frame
                continue

            # Calculate new accumulated bbox
            new_x1 = min(accumulated_bbox[0], next_bbox[0])
            new_y1 = min(accumulated_bbox[1], next_bbox[1])
            new_x2 = max(accumulated_bbox[2], next_bbox[2])
            new_y2 = max(accumulated_bbox[3], next_bbox[3])

            new_accumulated_bbox = [new_x1, new_y1, new_x2, new_y2]

            # Check for limit
            if check_limit(new_accumulated_bbox, limit_w, limit_h):
                # Exceeds limit, the segment ends at the previous frame (segment_end_frame is already correct)
                # Note: The actual end frame should be the last successful frame,
                # but for simplicity, we break and use the previous segment_end_frame
                break
            else:
                # Within limits, update accumulated bbox and segment end frame
                accumulated_bbox = new_accumulated_bbox
                segment_end_frame = next_frame  # The segment end frame is always the frame that successfully accumulated

        # 3. Determine and record the segment
        split_segments.append((current_start_frame, segment_end_frame))

        # 4. Calculate the starting frame for the next segment (considering overlap)
        # New start point is segment_end_frame - overlap_frames + 1
        next_start_frame = segment_end_frame - overlap_frames + 1

        # If the segment already covers the max frame, stop
        if segment_end_frame >= max_frame:
            break

        # The next segment's start frame must be at least the next frame after the successful one
        # Use the max of (overlap-adjusted start) and (next frame index in all_frames)

        # Find the index of segment_end_frame in all_frames
        end_idx_in_all_frames = np.where(all_frames == segment_end_frame)[0][0]

        # Next candidate frame in all_frames
        if end_idx_in_all_frames + 1 < len(all_frames):
            next_frame_after_segment = all_frames[end_idx_in_all_frames + 1]
        else:
            # If segment_end_frame is the last frame, break is handled above, but set to max_frame + 1 as safeguard
            next_frame_after_segment = max_frame + 1

        # The true next start frame is the maximum of the overlap-adjusted start and the next frame in sequence
        # This handles cases where frames are missing
        current_start_frame = max(next_start_frame, next_frame_after_segment)

        # If the new start frame exceeds the max frame, break
        if current_start_frame > max_frame:
            break

    return split_segments


def generate_output_df(
    df: pd.DataFrame,
    all_segments: dict[int, list[tuple[int, int]]],
    original_bbox_count: int,
    limit_w,
    limit_h,
) -> pd.DataFrame:
    """Generates the final DataFrame based on the split results for all masks"""

    final_cols = {}

    # Assume the input df contains the complete frame sequence and original bboxes
    df = df.reset_index(drop=True)

    # --- Core Logic: Fill final_cols based on all_segments ---

    # Extract the complete mask sequence (original bbox data, used to fill the segment)
    all_frames = df["frame"].values

    def _get_single_mask_series(df_inner, index):
        bbox_series = df_inner["bboxes"].apply(parse_bbox_string)

        def extract_and_convert(x, index):
            if index < len(x):
                bbox = x[index]
                if isinstance(bbox, np.ndarray):
                    return bbox.tolist()
                if (
                    isinstance(bbox, list)
                    and len(bbox) == 1
                    and isinstance(bbox[0], list)
                ):
                    return bbox[0]
                return bbox
            return NULL_BBOX

        return bbox_series.apply(lambda x: extract_and_convert(x, index))

    for mask_idx, current_mask_segments in all_segments.items():
        original_mask_series = _get_single_mask_series(df, mask_idx)
        original_mask_series.index = df["frame"]
        for seg_idx, (start_frame, end_frame) in enumerate(current_mask_segments):
            seg_col_name = f"mask_{mask_idx}_seg_{seg_idx}"

            new_seg_series = pd.Series(data=[NULL_BBOX] * len(df), index=df["frame"])

            for frame in range(start_frame, end_frame + 1):
                if frame in original_mask_series.index:
                    new_seg_series.loc[frame] = original_mask_series.loc[frame]

            final_cols[seg_col_name] = new_seg_series
        for seg_idx in range(1, len(current_mask_segments)):
            current_seg_col_name = f"mask_{mask_idx}_seg_{seg_idx}"
            prev_seg_col_name = f"mask_{mask_idx}_seg_{seg_idx - 1}"

            (start_frame, end_frame) = current_mask_segments[seg_idx]
            prev_mask_series = final_cols[prev_seg_col_name]

            actual_start_frame = -1
            first_non_null_bbox = NULL_BBOX
            for frame in all_frames:
                if frame >= start_frame and frame <= end_frame:
                    bbox = original_mask_series.get(frame, NULL_BBOX)
                    if bbox != NULL_BBOX:
                        first_non_null_bbox = bbox
                        actual_start_frame = frame
                        break

            if actual_start_frame == -1:
                continue

            current_seg_data = final_cols[current_seg_col_name].copy()

            last_valid_bbox = first_non_null_bbox

            for frame in range(actual_start_frame - 1, -1, -1):
                if frame < actual_start_frame - OVERLAP_FRAMES:
                    break
                bbox_prev_seg = prev_mask_series.values[frame:actual_start_frame]

                min_bbox = calculate_min_enclosing_rect(
                    bbox_prev_seg, first_non_null_bbox
                )

                if is_over_limit_func(min_bbox, limit_w):
                    current_seg_data[frame] = last_valid_bbox
                else:
                    current_seg_data[frame] = bbox_prev_seg[-1]
                    last_valid_bbox = bbox_prev_seg[-1]

            final_cols[current_seg_col_name] = current_seg_data

    # --- Construct the final output DataFrame ---

    # 1. Create a DataFrame containing all newly generated columns
    if not final_cols:
        # If final_cols is empty, no segments were generated
        final_output_df = pd.DataFrame(
            {"frame": df["frame"], "bboxes": [str([])] * len(df)}
        )
        return final_output_df

    new_cols_df = pd.DataFrame(final_cols)

    # 2. Concatenate 'frame' column with the newly generated columns
    output_df = pd.DataFrame({"frame": df["frame"]}).reset_index(drop=True)
    # Ensure new_cols_df and output_df indices are aligned
    new_cols_df.index = output_df.index
    output_df = pd.concat([output_df, new_cols_df], axis=1)

    # ----------------------------------------------------------------------

    # Combine all split sequences into the final 'bboxes' column
    output_cols = list(final_cols.keys())

    def combine_all_bboxes(row):
        # Extract bboxes for all segment columns for the current row
        combined_masks = [row[col] for col in output_cols]
        return str(combined_masks)

    # Combine into the final bboxes string column
    final_output_df = pd.DataFrame()
    final_output_df["frame"] = output_df["frame"]
    final_output_df["bboxes"] = output_df.apply(combine_all_bboxes, axis=1)

    return final_output_df


def is_over_limit_func(bbox, limit_w):
    return bool(bbox[2] - bbox[0] > limit_w or bbox[3] - bbox[1])


def calculate_min_enclosing_rect(bboxes, bbox1):
    """
    Calculates the minimum enclosing rectangle (bounding box) for a sequence of input BBoxes,
    including an initial bbox1.

    Parameters:
        bboxes (list of tuples/lists): The sequence of BBoxes, where each BBox is [x1, y1, x2, y2].
        bbox1 (list/tuple): The initial BBox [x1, y1, x2, y2] to start the calculation from.

    Returns:
        list: The minimum enclosing rectangle [min_x1, min_y1, max_x2, max_y2] or NULL_BBOX.
    """
    valid_bboxes = [bbox for bbox in bboxes if bbox != NULL_BBOX]

    if not valid_bboxes:
        return NULL_BBOX

    # Initialization: Use bbox1's coordinates to initialize min/max values
    min_x1 = bbox1[0]
    min_y1 = bbox1[1]
    max_x2 = bbox1[2]
    max_y2 = bbox1[3]

    # Iterate through all valid BBoxes and update the minimum/maximum coordinates
    for x1, y1, x2, y2 in valid_bboxes:
        min_x1 = min(min_x1, x1)
        min_y1 = min(min_y1, y1)
        max_x2 = max(max_x2, x2)
        max_y2 = max(max_y2, y2)
    return [min_x1, min_y1, max_x2, max_y2]


def check_big_mask(df: pd.DataFrame, limit_w, limit_h):
    """Check if any mask in any frame exceeds the predefined limits."""
    for bbox_list_str in df["bboxes"]:
        bbox_list = parse_bbox_string(bbox_list_str)
        for bbox in bbox_list:
            if check_limit(bbox, limit_w, limit_h):
                print("check_big_mask", bbox)
                return True
    return False


def split_bbox(df: pd.DataFrame, limit_w, limit_h):
    """
    Main function to perform temporal (time-based) splitting based on accumulated BBox size.
    It runs after the spatial splitting (split_space).
    """
    # If any single mask exceeds the limit, return the DataFrame without further temporal splitting (already handled by split_space)
    if check_big_mask(df, limit_w, limit_h):
        return df

    # --- Running Logic ---
    # 1. Splitting Logic: Calculate segments independently for each Mask
    all_segments: dict[int, list[tuple[int, int]]] = {}

    # Determine the number of original masks (assuming the first frame is representative)
    try:
        original_bbox_count = len(parse_bbox_string(df["bboxes"].iloc[0]))
    except (ValueError, IndexError, TypeError):
        original_bbox_count = 0
        # Attempt to find the max number of masks if the first row is empty
        for bbox_list_str in df["bboxes"]:
            original_bbox_count = max(
                original_bbox_count, len(parse_bbox_string(bbox_list_str))
            )
        if original_bbox_count == 0:
            return df

    for mask_idx in range(original_bbox_count):
        # Get the full mask sequence (including NULL_BBOX)
        mask_sequence = get_mask_sequence(df.copy(), mask_idx, original_bbox_count)

        # Perform temporal splitting
        segments = split_single_mask_sequence(
            mask_sequence, limit_w, limit_h, OVERLAP_FRAMES
        )
        all_segments[mask_idx] = segments

    # 2. Generate Output DataFrame
    output_df = generate_output_df(
        df.copy(), all_segments, original_bbox_count, limit_w, limit_h
    )
    return output_df


def _split_bbox_single_dimension(
    bbox: list[int], limit: int, overlap: int, dimension: str
) -> list[list[int]]:
    """Splits a single bbox along the specified dimension ('w' or 'h'). Returns two sub bboxes."""

    x1, y1, x2, y2 = bbox

    if dimension == "w":
        # Box 1: Left side
        x_end_1 = x1 + (x2 - x1 + overlap) // 2
        bbox_1 = [x1, y1, x_end_1, y2]

        # Box 2: Right side, adjust start point for overlap
        x_start_2_adjusted = x_end_1 - overlap
        x_start_2_final = max(x_start_2_adjusted, x1)
        bbox_2 = [x_start_2_final, y1, x2, y2]
        return [bbox_1, bbox_2]

    elif dimension == "h":
        # Box 1: Top side
        y_end_1 = y1 + (y2 - y1 + overlap) // 2
        bbox_1 = [x1, y1, x2, y_end_1]

        # Box 2: Bottom side, adjust start point for overlap
        y_start_2_adjusted = y_end_1 - overlap
        y_start_2_final = max(y_start_2_adjusted, y1)
        bbox_2 = [x1, y_start_2_final, x2, y2]
        return [bbox_1, bbox_2]

    return [bbox, bbox]


def post_process_remove_null_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-processing step: Removes columns (mask indices) that are [0, 0, 0, 0] in all frames.
    """
    if df.empty:
        return df

    # 1. Parse all bboxes
    all_bboxes_list_of_lists = df["bboxes"].apply(parse_bbox_string).tolist()

    if not all_bboxes_list_of_lists:
        return df

    # Determine the maximum column count L_max
    L_max = (
        len(all_bboxes_list_of_lists[0])
        if all_bboxes_list_of_lists and all_bboxes_list_of_lists[0]
        else 0
    )
    if L_max == 0:
        return df

    # 2. Identify columns to keep (non-all-null columns)
    columns_to_keep = []

    for col_index in range(L_max):
        is_all_null = True

        # Iterate through all rows (frames)
        for row_bboxes in all_bboxes_list_of_lists:
            # Check if the current column's bbox is NULL_BBOX
            # Ensure the current column index is within bounds for this row (if lengths are inconsistent)
            current_bbox = (
                row_bboxes[col_index] if col_index < len(row_bboxes) else NULL_BBOX
            )

            if current_bbox != NULL_BBOX:
                is_all_null = False
                break  # Found one non-null, this column must be kept

        if not is_all_null:
            columns_to_keep.append(col_index)

    # 3. Build the new bboxes sequence
    new_bboxes_series = []
    for row_bboxes in all_bboxes_list_of_lists:
        # Only keep the columns that should be kept
        filtered_bboxes = [
            row_bboxes[col_index]
            for col_index in columns_to_keep
            if col_index < len(row_bboxes)
        ]
        # For safety, ensure the final list is padded up to the new length if needed,
        # but here we rely on the split_space logic to ensure consistent column counts before this step
        new_bboxes_series.append(str(filtered_bboxes))

    df_cleaned = df.copy()
    df_cleaned["bboxes"] = new_bboxes_series
    return df_cleaned


def temporal_overlap_post_process(
    df_split: pd.DataFrame,
    df_original: pd.DataFrame,
    overlap_frames: int = 9,
    C_max: int = 4,
) -> pd.DataFrame:
    """
    Post-processing step: Applies temporal overlap logic on the spatially split DF.
    For each sub-mask (column), the [0, 0, 0, 0] entries in the overlap_frames
    before its sequence start are replaced by the original source mask's bbox.

    Args:
        df_split (pd.DataFrame): DataFrame after spatial splitting and L_max padding.
        df_original (pd.DataFrame): DataFrame containing the original 'bboxes'.
        overlap_frames (int): Number of temporal overlap frames (e.g., 9).
        C_max (int): Max number of split sub-masks for each original mask (e.g., 4).
    """
    if df_split.empty or df_original.empty:
        return df_split

    # 1. Prepare data

    # Determine L_max (column count of the split DF)
    try:
        L_max = len(parse_bbox_string(df_split["bboxes"].iloc[0]))
    except (KeyError, IndexError):
        L_max = 0
        return df_split  # Handle case where bboxes column is empty

    # Convert bboxes of df_split to List[List[int]] matrix
    split_bboxes_matrix = df_split["bboxes"].apply(parse_bbox_string).tolist()
    # Convert bboxes of df_original to List[List[int]] matrix
    original_bboxes_matrix = df_original["bboxes"].apply(parse_bbox_string).tolist()

    # 2. Iterate through each split column (mask index in the final L_max list)

    for split_col_idx in range(L_max):
        # Determine which original mask group (M0, M1, ...) this column belongs to
        original_mask_idx = split_col_idx // C_max

        # 3. Find the first non-[0, 0, 0, 0] frame for this column (i.e., the start of the split sequence)
        start_frame_index = -1
        for row_idx, row_bboxes in enumerate(split_bboxes_matrix):
            if (
                split_col_idx < len(row_bboxes)
                and row_bboxes[split_col_idx] != NULL_BBOX
            ):
                start_frame_index = row_idx
                break

        if start_frame_index == -1:
            continue  # This column is all [0, 0, 0, 0], no need to process

        # 4. Determine the range of frames to be fixed
        # Fix starts from overlap_frames before start_frame_index
        fix_start_row_idx = max(0, start_frame_index - overlap_frames)
        fix_end_row_idx = (
            start_frame_index  # Fix up to the frame before the split sequence start
        )

        # 5. Apply overlap logic
        for row_idx in range(fix_start_row_idx, fix_end_row_idx):
            # Check if the current frame in the split column is NULL_BBOX
            current_bbox = split_bboxes_matrix[row_idx][split_col_idx]

            # Only replace if the split bbox is NULL_BBOX
            if (current_bbox == NULL_BBOX) and (
                original_mask_idx < len(original_bboxes_matrix[row_idx])
            ):
                original_bbox = original_bboxes_matrix[row_idx][original_mask_idx]
                # Replacement
                split_bboxes_matrix[row_idx][split_col_idx] = original_bbox

    # 6. Convert the fixed matrix back to DataFrame
    new_bboxes_series = [str(row) for row in split_bboxes_matrix]
    df_new = df_split.copy()
    df_new["bboxes"] = new_bboxes_series

    return df_new


def split_space(
    df: pd.DataFrame,
    overlap_w: int = 400,
    overlap_h: int = 200,
    limit_w=1700,
    limit_h=960,
) -> pd.DataFrame:
    """
    Implements the 1->1, 2, 4 non-exclusive splitting logic,
    L_max is fixed to L_original * C_max (max number of sub-masks) for padding.
    The split sub-bboxes are filled based on their original mask's group position, simulating column operation.
    """

    new_bboxes_series = []

    # Get the length of the original sequence L_original
    try:
        L_original = len(parse_bbox_string(df["bboxes"].iloc[0]))
    except (ValueError, IndexError, TypeError):
        L_original = 0
        # Handle inconsistent list lengths by finding the max length
        for bbox_list_str in df["bboxes"]:
            L_original = max(L_original, len(parse_bbox_string(bbox_list_str)))
        if L_original == 0:
            return df

    # Max number of sub-masks C_max (assuming W+H split max is 4)
    C_max = 4

    # Set the fixed output length L_max = L_original * C_max
    L_max = L_original * C_max

    for bbox_list_str in df["bboxes"]:
        original_bboxes = parse_bbox_string(bbox_list_str)
        # Initialize the final list of length L_max, used for filling by column position
        final_bboxes_list = [NULL_BBOX] * L_max

        # Iterate through the original masks (simulating groups for column operation)
        for original_mask_idx in range(L_original):
            # Ensure the current original mask exists in this frame
            if original_mask_idx >= len(original_bboxes):
                continue  # All positions in the group remain [0,0,0,0]

            bbox = original_bboxes[original_mask_idx]

            if bbox == NULL_BBOX:
                continue  # All positions in the group remain [0,0,0,0]

            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            w_split = width > limit_w
            h_split = height > limit_h

            sub_bboxes = []

            if w_split and h_split:
                # Both width and height exceed limit: 1 -> 4
                w_split_boxes = _split_bbox_single_dimension(
                    bbox, limit_w, overlap_w, "w"
                )
                for w_box in w_split_boxes:
                    h_split_boxes = _split_bbox_single_dimension(
                        w_box, limit_h, overlap_h, "h"
                    )
                    sub_bboxes.extend(h_split_boxes)

            elif w_split:
                # Only width exceeds limit: 1 -> 2
                sub_bboxes = _split_bbox_single_dimension(bbox, limit_w, overlap_w, "w")

            elif h_split:
                # Only height exceeds limit: 1 -> 2
                sub_bboxes = _split_bbox_single_dimension(bbox, limit_h, overlap_h, "h")

            else:
                # Neither exceeds limit: 1 -> 1
                sub_bboxes.append(bbox)

            # --- Fill by group position (simulating column operation) ---
            start_index = original_mask_idx * C_max  # M0: 0, M1: 4

            for i, sub_bbox in enumerate(sub_bboxes):
                # Fill the sub-bbox into the corresponding position in the group
                if start_index + i < L_max:
                    final_bboxes_list[start_index + i] = sub_bbox

            # The remaining positions in the group (e.g., 2 positions after 1->2 split) remain [0,0,0,0]

        # Convert the final list back to string format
        new_bboxes_series.append(str(final_bboxes_list))

    df_new = df.copy()
    df_new["bboxes"] = new_bboxes_series

    return df_new
