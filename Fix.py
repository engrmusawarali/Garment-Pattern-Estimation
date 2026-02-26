import json
from PIL import Image, ImageDraw

# The JSON data you provided
json_data = {
    "pattern": {
        "panels": {
            "top_front": {
                "vertices": [[0.0, 0.0], [55.96, 0.02], [52.03, 56.96], [48.08, 79.57], [36.11, 79.58], [27.37, 73.37],
                             [18.69, 79.28], [6.75, 79.11], [3.06, 58.02]]},
            "top_back": {
                "vertices": [[0.0, 0.0], [66.26, 0.29], [56.80, 63.96], [52.84, 86.47], [41.14, 86.53], [24.12, 86.26],
                             [11.28, 86.48], [7.41, 64.87]]},
            "sleeve_lf": {"vertices": [[0.0, 0.0], [45.08, 0.09], [41.64, 22.95], [-0.06, 28.52]]},
            "sleeve_lb": {"vertices": [[0.0, 0.0], [39.90, 8.11], [43.77, 28.45], [-0.11, 28.64]]},
            "sleeve_rf": {"vertices": [[0.0, 0.0], [40.96, 4.33], [44.81, 27.37], [0.00, 27.20]]},
            "sleeve_rb": {"vertices": [[0.0, 0.0], [44.40, 0.15], [40.77, 20.31], [-0.25, 29.69]]},
            "skirt_back": {
                "vertices": [[0.0, 0.0], [56.26, -0.46], [57.65, 39.10], [53.10, 52.98], [3.14, 52.73], [-1.21, 37.45]]}
        }
    }
}

# Setup Image (Widened to fit all panels)
img = Image.new('RGB', (1600, 800), 'white')
draw = ImageDraw.Draw(img)

x_offset = 80
y_offset = 150
scale = 5  # Increased scale to see detail

print("Starting to draw panels...")

for name, p_data in json_data["pattern"]["panels"].items():
    try:
        # Convert vertices to tuples and scale them
        pts = [(v[0] * scale + x_offset, v[1] * scale + y_offset) for v in p_data["vertices"]]

        if len(pts) > 1:
            # Removed 'width' to prevent TypeError in older Pillow versions
            draw.polygon(pts, outline='blue')
            draw.text((pts[0][0], pts[0][1] - 20), name, fill='black')
            print(f"✅ Drew {name} ({len(pts)} vertices)")

        # Move next panel to the right
        x_offset += 200
        if x_offset > 1400:
            x_offset = 80
            y_offset += 300

    except Exception as e:
        print(f"❌ Could not draw {name}: {e}")

img.save("MY_PREDICTED_GARMENT.png")
print("\n🎉 SUCCESS! File saved as: MY_PREDICTED_GARMENT.png")