"""Checks on the figures drawn by the analysis scripts."""


def check_titles(fig, rows):
    """Fail if a left-aligned panel title leaves the figure or overlaps the title of its right neighbour.

    `rows` is a list of lists of axes, one list per row of panels; a single row of panels is `[axes]`.
    Matplotlib offers no public way to read the extent of a title set with loc="left", so the private
    attribute `_left_title` of the axes is used. A later matplotlib release may rename it; the check then
    stops with an AttributeError and must be adapted.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [[ax._left_title.get_window_extent(renderer) for ax in row] for row in rows]
    inside = all(fig.bbox.x0 <= b.x0 and b.x1 <= fig.bbox.x1 for row in boxes for b in row)
    apart = all(row[i].x1 < row[i + 1].x0 for row in boxes for i in range(len(row) - 1))
    assert inside and apart, "titles overlap or leave the figure"
