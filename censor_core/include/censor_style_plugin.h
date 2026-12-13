/*
 * censor_style_plugin.h: the interface of a custom censor style written in C or C++ (censor_core >= 2.3).
 *
 * A custom style is a shared library that censor_core loads for a censor_style of type 'custom'
 * (see the censor config docs). CensorTool builds it from <custom_styles_dir>/<name>/style.cpp; it can also be
 * built by hand:
 *
 *     c++ -std=c++17 -O2 -shared -fPIC -I<this folder> style.cpp -o style.so
 *
 * The interface is plain C (no C++ or OpenCV types), so a plugin keeps working with a censor_core built by another
 * compiler or against another OpenCV. Images are 8-bit BGR, rows `stride` bytes apart.
 *
 * Functions the plugin defines (extern "C"):
 *
 *   int cs_censor(cs_image* region, const cs_mask* mask, const cs_options* options, const cs_context* context,
 *                 char* error, int error_size);                                                       required
 *       Censor `region` in place: a copy of the image inside the area's bounding rectangle. Only the pixels where
 *       mask is non-zero (the area's outline) are copied back into the image.
 *
 *   int cs_validate(const cs_options* options, char* error, int error_size);                         optional
 *       Called when a censor config is loaded. Return non-zero to reject the options.
 *
 *   int cs_inverse(cs_image* image, const cs_options* options, char* error, int error_size);         optional
 *       Censor a copy of the whole image, so the style can be the inverse_censor_style.
 *
 *   int cs_priority(void);                                                                             optional
 *       Draw order among the boxes of one image, lower first (ai_remove 0, blur 5, pixel 10, bar 20, debug 100).
 *       Default 15.
 *
 * Every function returning int returns 0 on success; on failure it writes a message into `error` (use
 * cs_set_error) and returns non-zero, which fails the image or video (nothing is left uncensored).
 *
 * Several images may be censored at the same time: cs_censor and cs_inverse must be thread-safe.
 * Pointers passed to a function are only valid during that call.
 */
#ifndef CENSOR_STYLE_PLUGIN_H
#define CENSOR_STYLE_PLUGIN_H

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CS_PLUGIN_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cs_image {
    unsigned char* data;       /* first pixel, BGR */
    int width;
    int height;
    int stride;                /* bytes from one row to the next */
    int channels;              /* 3 */
} cs_image;

typedef struct cs_mask {
    const unsigned char* data; /* 255 inside the area, 0 outside */
    int width;
    int height;
    int stride;
} cs_mask;

typedef struct cs_context {
    const cs_image* image;     /* the whole image, read-only (do not write through data) */
    int x, y, width, height;   /* the region's rectangle in image */
    const int* polygon;        /* the area's outline in image coordinates: x0, y0, x1, y1, ... */
    int polygon_points;        /* number of points (polygon has 2 * polygon_points ints) */
    const char* label;
    float score;
} cs_context;

/*
 * The options: the censor_style keys other than type and name. Values are text: numbers as written by a JSON
 * encoder ("12", "0.5"), strings without quotes, booleans as "true"/"false", null as "null", and lists or mappings
 * as JSON.
 */
typedef struct cs_options {
    int count;
    const char* const* keys;
    const char* const* values;
    const char* json;          /* all options as one JSON object */
} cs_options;

/* ------------------------------------------------ helpers ------------------------------------------------ */

/* The value of key, or NULL when it is not set. */
static inline const char* cs_option(const cs_options* options, const char* key) {
    for (int i = 0; i < options->count; ++i)
        if (strcmp(options->keys[i], key) == 0)
            return options->values[i];
    return NULL;
}

static inline double cs_option_double(const cs_options* options, const char* key, double fallback) {
    const char* value = cs_option(options, key);
    if (value == NULL) return fallback;
    char* end = NULL;
    double result = strtod(value, &end);
    return (end != value && *end == '\0') ? result : fallback;
}

static inline int cs_option_int(const cs_options* options, const char* key, int fallback) {
    return (int)cs_option_double(options, key, (double)fallback);
}

/* 1 for "true", 0 for "false", fallback otherwise. */
static inline int cs_option_bool(const cs_options* options, const char* key, int fallback) {
    const char* value = cs_option(options, key);
    if (value == NULL) return fallback;
    if (strcmp(value, "true") == 0) return 1;
    if (strcmp(value, "false") == 0) return 0;
    return fallback;
}

/* Whether key is set and its value is a number. */
static inline int cs_option_is_number(const cs_options* options, const char* key) {
    const char* value = cs_option(options, key);
    if (value == NULL || *value == '\0') return 0;
    char* end = NULL;
    strtod(value, &end);
    return *end == '\0';
}

/* Writes a printf-style message into error and returns 1, so a function can `return cs_set_error(...)`. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static inline int cs_set_error(char* error, int error_size, const char* format, ...) {
    if (error != NULL && error_size > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, (size_t)error_size, format, args);
        va_end(args);
    }
    return 1;
}

/* The ABI version this plugin was built for; censor_core refuses plugins built for another one. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak, visibility("default")))
#endif
int cs_abi_version(void) { return CS_PLUGIN_ABI_VERSION; }

#ifdef __cplusplus
}
#endif

#endif /* CENSOR_STYLE_PLUGIN_H */
