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

/** Moves every point away from the centroid by (offsetX, offsetY) along its centroid ray. */
Polygon expandShape(const Polygon& points, float offsetX, float offsetY);

/** Center of the axis-aligned bounding box of the points. */
cv::Point boundingBoxCenter(const Polygon& points);

/** Chaikin corner-cutting; each iteration doubles the number of points. */
Polygon chaikin(const Polygon& points, int iterations = 2);

#endif // CENSORCORE_GEOMETRY_POLYGON_H
