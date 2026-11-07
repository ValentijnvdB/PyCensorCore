#ifndef CENSORCORE_GEOMETRY_POLYGON_H
#define CENSORCORE_GEOMETRY_POLYGON_H

#include <vector>

#include <opencv2/core.hpp>

using Polygon = std::vector<cv::Point>;

/** Absolute area of a closed polygon. */
double polygonArea(const Polygon& poly);

/** True if the two closed polygons share any area or boundary. */
bool polygonsIntersect(const Polygon& a, const Polygon& b);

/**
 * Intersects two polygons (concave allowed, no holes).
 * Returns the largest resulting piece, or an empty polygon if they don't overlap.
 */
Polygon intersectPolygons(const Polygon& a, const Polygon& b);

/** Unions two polygons and returns the largest resulting outline (a if the union is empty). */
Polygon unionPolygons(const Polygon& a, const Polygon& b);

/**
 * Scales the polygon around the center of its bounding box.
 * scaleX = 1.1 makes it 10% wider; values < 1 shrink it.
 */
Polygon scaleShape(const Polygon& points, float scaleX, float scaleY);

/** Chaikin corner-cutting; each iteration doubles the number of points. */
Polygon chaikin(const Polygon& points, int iterations = 2);

#endif // CENSORCORE_GEOMETRY_POLYGON_H
