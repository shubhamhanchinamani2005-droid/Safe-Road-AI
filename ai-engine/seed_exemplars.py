"""
seed_exemplars.py - Generates seed reference exemplars for the SafeRoad AI dataset.
"""

import os
import cv2
import numpy as np

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")

def create_asphalt_texture(h=480, w=640, base_val=80, noise_std=12):
    np.random.seed(42)
    # Granular aggregate noise
    asphalt = np.random.normal(base_val, noise_std, (h, w)).clip(25, 170).astype(np.uint8)
    # Add fine aggregate speckles
    speckles = np.random.choice([0, 15, -15], size=(h, w), p=[0.90, 0.05, 0.05]).astype(np.int16)
    asphalt = np.clip(asphalt.astype(np.int16) + speckles, 20, 180).astype(np.uint8)
    return cv2.cvtColor(asphalt, cv2.COLOR_GRAY2BGR)

def generate_pothole(filename, center=(320, 240), axes=(85, 60), angle=15, depth_color=(20, 20, 20)):
    img = create_asphalt_texture(base_val=85, noise_std=12)
    # Draw crater cavity with jagged edges
    cavity_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.ellipse(cavity_mask, center, axes, angle, 0, 360, 255, -1)
    
    # Add roughness to cavity rim
    noise = np.random.normal(0, 8, img.shape[:2]).astype(np.int16)
    cavity_blur = cv2.GaussianBlur(cavity_mask, (15, 15), 0)
    
    for c in range(3):
        channel = img[:, :, c].astype(np.int16)
        crater_val = int(depth_color[c])
        # Blend dark cavity inside
        factor = (cavity_blur / 255.0) ** 1.5
        blended = channel * (1.0 - factor) + (crater_val + noise * 0.3) * factor
        img[:, :, c] = np.clip(blended, 10, 240).astype(np.uint8)

    # Broken aggregate edges around the hole
    cv2.ellipse(img, center, (axes[0]+6, axes[1]+5), angle, 0, 360, (45, 45, 45), 3)
    cv2.imwrite(os.path.join(DATASET_DIR, "pothole", filename), img)

def generate_cracks(filename, crack_type="alligator"):
    img = create_asphalt_texture(base_val=80, noise_std=11)
    if crack_type == "alligator":
        # Spiderweb / alligator mesh cracking
        np.random.seed(101)
        grid_pts = []
        for y in range(80, 420, 60):
            for x in range(100, 560, 70):
                jitter_x = x + np.random.randint(-18, 18)
                jitter_y = y + np.random.randint(-18, 18)
                grid_pts.append((jitter_x, jitter_y))
        for i in range(len(grid_pts)):
            for j in range(i+1, min(i+4, len(grid_pts))):
                if np.hypot(grid_pts[i][0]-grid_pts[j][0], grid_pts[i][1]-grid_pts[j][1]) < 90:
                    cv2.line(img, grid_pts[i], grid_pts[j], (15, 15, 15), np.random.choice([2, 3]))
    elif crack_type == "transverse":
        # Long transverse crack across road
        pts = [(60, 200), (140, 230), (220, 215), (310, 260), (400, 245), (490, 290), (580, 280)]
        for i in range(len(pts)-1):
            cv2.line(img, pts[i], pts[i+1], (12, 12, 12), 3)
            # secondary branches
            cv2.line(img, (pts[i][0]+15, pts[i][1]+25), (pts[i+1][0]+10, pts[i+1][1]+25), (18, 18, 18), 2)
    else:
        # Longitudinal fissure
        pts = [(240, 40), (260, 120), (250, 200), (280, 290), (270, 380), (290, 440)]
        for i in range(len(pts)-1):
            cv2.line(img, pts[i], pts[i+1], (14, 14, 14), 4)
            cv2.line(img, (pts[i][0]-30, pts[i][1]+30), (pts[i][0], pts[i][1]), (20, 20, 20), 2)

    cv2.imwrite(os.path.join(DATASET_DIR, "cracked_road", filename), img)

def generate_faded_markings(filename, stripe_type="white"):
    img = create_asphalt_texture(base_val=75, noise_std=10)
    stripe_color = (200, 205, 205) if stripe_type == "white" else (30, 180, 220) # yellow BGR
    # Draw stripe down center
    pts = np.array([[290, 40], [350, 40], [380, 440], [260, 440]], dtype=np.int32)
    stripe_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillPoly(stripe_mask, [pts], 255)
    
    # Simulate wear / chipping by erasing chunks of the stripe
    np.random.seed(202)
    wear_mask = np.ones(img.shape[:2], dtype=np.float32)
    for _ in range(35):
        cx, cy = np.random.randint(260, 380), np.random.randint(40, 440)
        cv2.circle(wear_mask, (cx, cy), np.random.randint(8, 28), 0.0, -1)
    wear_mask = cv2.GaussianBlur(wear_mask, (9, 9), 0)
    
    for c in range(3):
        paint = stripe_color[c]
        eff_mask = (stripe_mask / 255.0) * wear_mask * 0.70
        blended = img[:, :, c] * (1.0 - eff_mask) + paint * eff_mask
        img[:, :, c] = np.clip(blended, 0, 255).astype(np.uint8)

    cv2.imwrite(os.path.join(DATASET_DIR, "faded_lane_markings", filename), img)

def generate_broken_sign(filename):
    img = create_asphalt_texture(base_val=90, noise_std=14) # roadside background
    # Add a broken/bent traffic sign on roadside
    # Sign post (tilted)
    cv2.line(img, (320, 460), (360, 180), (120, 125, 130), 10)
    # Sign face: Octagon or diamond bent at angle
    pts = np.array([[330, 80], [420, 70], [460, 140], [430, 210], [350, 220], [300, 150]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (30, 40, 190)) # red stop sign base
    cv2.polylines(img, [pts], True, (240, 240, 240), 4)
    # Damage fracture on sign
    cv2.line(img, (310, 100), (420, 190), (20, 20, 20), 4)
    cv2.line(img, (380, 80), (370, 200), (20, 20, 20), 3)
    cv2.imwrite(os.path.join(DATASET_DIR, "broken_sign", filename), img)

def generate_normal_road(filename, tone=85):
    img = create_asphalt_texture(base_val=tone, noise_std=10)
    cv2.imwrite(os.path.join(DATASET_DIR, "normal_road", filename), img)

def run():
    print("Generating seed dataset exemplars...")
    # Potholes
    generate_pothole("pothole_deep_crater.jpg", (320, 240), (95, 65), 15, (15, 15, 15))
    generate_pothole("pothole_medium_oval.jpg", (300, 210), (75, 50), -20, (25, 25, 25))
    generate_pothole("pothole_wide_depression.jpg", (340, 260), (110, 70), 5, (20, 20, 20))
    
    # Cracks
    generate_cracks("crack_alligator_mesh.jpg", "alligator")
    generate_cracks("crack_transverse_line.jpg", "transverse")
    generate_cracks("crack_longitudinal_branch.jpg", "longitudinal")
    
    # Faded Lane Markings
    generate_faded_markings("faded_marking_white_stripe.jpg", "white")
    generate_faded_markings("faded_marking_yellow_divider.jpg", "yellow")
    generate_faded_markings("faded_marking_eroded_center.jpg", "white")

    # Broken Signs
    generate_broken_sign("broken_traffic_sign_bent.jpg")
    generate_broken_sign("damaged_roadside_sign.jpg")

    # Normal Road
    generate_normal_road("clean_asphalt_smooth.jpg", 80)
    generate_normal_road("clean_asphalt_medium.jpg", 95)
    generate_normal_road("clean_asphalt_dark.jpg", 65)

    print("Seed exemplars generated successfully in ai-engine/dataset/")

if __name__ == "__main__":
    run()
