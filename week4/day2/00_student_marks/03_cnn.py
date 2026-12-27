"""
Problem statement
Imagine a bright window beside a dark wall. Where does the wall end?
Find the change from dark to bright in a picture small enough to draw by hand.

Run from the repository root. This example needs only Python.
python week4/day2/00_student_marks/03_cnn.py
"""

# A pixel is one tiny square of a picture. Here 0 means dark and 1 means bright.
# Each list is one row. Both rows show the same wall and window.
picture = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
]

# A convolutional neural network (CNN) looks for small patterns in an image.
# We will build one edge detector, just one part of a CNN.
# A filter is a small grid of weights. Our two rows both use [-1, 1].
# We choose these weights by hand.
# Training a CNN usually teaches it which weights to use.
left_weight = -1
right_weight = 1


def compare_pixels(left, right):
    """Give a positive score when the right pixel is brighter than the left."""
    # Each row of our filter has the same rule. Subtract the left pixel
    # from the right pixel. For dark then bright, 1 - 0 gives 1.
    return left * left_weight + right * right_weight


def demo_1():
    """Compare just two pixels before trying four."""
    print("Dark to dark:", compare_pixels(0, 0))      # 0 means no change.
    print("Dark to bright:", compare_pixels(0, 1))    # 1 is the edge we want.
    print("Bright to bright:", compare_pixels(1, 1))  # 0 even though both are bright.
    print("Bright to dark:", compare_pixels(1, 0))    # -1 is the opposite direction.


def scan_patch(start):
    """Look at two adjacent columns in both rows and return one response."""
    # A patch is the small piece of the picture under the filter.
    # Python counts from zero. At start = 1, we see the middle two columns.
    # Multiply each pixel by its own weight, just as we did with study hours.
    # The top row of the middle patch gives 0 × (-1) + 1 × 1 = 1.
    top_row = picture[0]
    top = compare_pixels(top_row[start], top_row[start + 1])
    # The bottom row gives the same result because our two rows match.
    bottom_row = picture[1]
    bottom = compare_pixels(bottom_row[start], bottom_row[start + 1])
    # One neuron now has four inputs. Add the two row results. Our bias is zero.
    bias = 0
    score = top + bottom + bias
    # ReLU keeps positive scores and replaces negative ones with zero.
    # We want dark to bright, so ignore a change in the opposite direction.
    return max(0, score)


def demo_2():
    """Slide the same four weights across the image one column at a time."""
    # With four columns, our two-column filter can start in three places.
    left = scan_patch(0)
    middle = scan_patch(1)
    right = scan_patch(2)
    # A feature map records how strongly the filter responds at each position.
    feature_map = [left, middle, right]
    print("Edge scores from left to right:", feature_map)
    # Expect [0, 2, 0]. Only the middle patch changes from dark to bright.
    # Try [0, 1, 1, 1] in BOTH rows above. Where will the 2 move?


demo_1()
demo_2()
