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
#endif //CENSORCORE_BOX_UTILS_H
