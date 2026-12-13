#ifndef CENSORCORE_BOX_UTILS_H
#define CENSORCORE_BOX_UTILS_H
#include "box.h"

/**
 * Merge overlapping boxes as much as possible.
 * Boxes whose polygons intersect are unioned together into a single Box.
 *
 * @param boxes   Input boxes (consumed by value, pass a copy if you need the original)
 * @param result  Output merged boxes
 */
void mergeBoxes(std::vector<Box> boxes, std::vector<Box>& result);

/**
 * Boxes whose polygons (transitively) intersect, unioned into one so a style censors the combined area once instead
 * of the overlap twice. A merged box takes its other fields from the group's highest-scoring box.
 *
 * @return (index in boxes of the group's first box, the merged box), sorted on that index
 */
std::vector<std::pair<size_t, Box>> mergeAreas(const std::vector<Box>& boxes);
#endif //CENSORCORE_BOX_UTILS_H
