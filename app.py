import streamlit as st
import numpy as np
import cv2
import json
import os
import tempfile

from analyzer import get_colors, get_embedding

from scipy.spatial import Voronoi
from numpy import dot, size
from numpy.linalg import norm


# AI STORY

from collections import defaultdict

default_story_factory = lambda: "A profound exploration of light, shadow, and the human spirit trapped in a single moment of time."

ai_stories = defaultdict(default_story_factory,{
    "The Supper at Emmaus.jpg": "The divine moment of recognition where light pierces the shadows of a simple meal.",
    "The Swing.jpg": "A playful, flirtatious moment of aristocratic leisure hidden in a lush, overgrown garden.",
    "The Third of May 1808.jpg": "The brutal, illuminated face of resistance against the dark machinery of war.",
    "The Tower of Babel.jpg": "A colossal monument to human ambition, destined to crumble under its own linguistic weight.",
    "The Treachery of Images.jpg": "A philosophical puzzle reminding us that the representation is never the object itself.",
    "The Two Fridas.jpg": "A dual portrait of a heart torn between tradition and modernity, blood and identity.",
    "Three Studies for Figures at the Base of a Crucifixion.jpg": "Distorted, screaming forms embodying the visceral agony of the human condition.",
    "Wanderer above the Sea of Fog.jpg": "The solitary soul standing before the vast, unknowable majesty of nature.",
    "Water Lilies.jpg": "A dreamlike immersion into the shifting colors and reflections of a quiet pond.",
    "Whaam!.jpg": "The explosive, comic-strip intensity of modern aerial combat turned into pop icon.",
    "Wheatfield with Crows.jpg": "A turbulent sky over golden fields, echoing the restless genius of a lonely mind.",
    "Whistler's Mother.jpg": "An austere study in grey and black, capturing the quiet dignity of maternal patience.",
    "Woman with a Parasol.jpg": "A fleeting breeze captured in light, as a family strolls through a sun-drenched field.",
    "The Creation of Adam.jpg": "The cosmic spark of life passing between the divine and the first man.",
    "The Dance.jpg": "A primal, rhythmic circle of figures celebrating the raw energy of life and movement.",
    "The Death of Marat.jpg": "The tragic stillness of a revolutionary martyr, frozen in his final, bath-bound moment.",
    "The Descent from the Cross.jpg": "The heavy, mournful gravity of faith as a savior is lowered into waiting arms.",
    "The Dream.jpg": "A lush, surreal jungle where a reclining nude listens to the music of the subconscious.",
    "The Fighting Temeraire.jpg": "A majestic warship being towed to its grave, signaling the end of a golden age.",
    "The Flaming June.jpg": "A vibrant, sun-soaked slumber draped in the orange robes of classical beauty.",
    "The Garden of Earthly Delights.jpg": "A triptych of madness, from paradisiacal beginnings to a surreal, chaotic hell.",
    "The Great Wave off Kanagawa.jpg": "The terrifying power of the ocean towering over fragile boats and distant mountains.",
    "The Gross Clinic.jpg": "The stark, bloody intersection of medical science and artistic realism.",
    "The Hay Wain.jpg": "A nostalgic, golden glimpse of rural England, where time moves like a slow river.",
    "The Hunters in the Snow.jpg": "A frigid, panoramic view of winter life, from the weary hunt to the frozen pond.",
    "The Kiss.jpg": "An eternal embrace wrapped in a shimmering, golden mosaic of love and pattern.",
    "The Lady of Shalott.jpg": "The tragic voyage of a cursed maiden drifting toward her inevitable end.",
    "The Large Bathers.jpg": "A monumental fusion of human form and landscape, seeking a new classical harmony.",
    "The Last Judgment.jpg": "A swirling, divine chaos where souls rise and fall in the ultimate cosmic reckoning.",
    "The Last Supper.jpg": "A tense, mathematical arrangement of betrayal and devotion during a final meal.",
    "The Lovers.jpg": "The frustration of intimacy separated by veils, where proximity is not connection.",
    "The Milkmaid.jpg": "A quiet, domestic ritual bathed in the soft, textured light of a Dutch kitchen.",
    "The Night Watch.jpg": "A dynamic burst of civic pride, emerging from the shadows in a grand procession.",
    "The Old Guitarist.jpg": "The melancholy blue of poverty and age, leaning into the comfort of a song.",
    "The Persistence of Memory.jpg": "A landscape where time itself melts, questioning the stability of reality.",
    "The Potato Eaters.jpg": "The honest, earthy labor of the poor, shared over a meager, lamp-lit meal.",
    "The Raft of the Medusa.jpg": "A desperate pyramid of hope and despair adrift on a violent, unforgiving sea.",
    "The Scream.jpg": "A visceral, blood-red sky echoing the silent shriek of modern anxiety.",
    "The Sleeping Gypsy.jpg": "A moonlit desert encounter between a wandering soul and a silent lion.",
    "The Son of Man.jpg": "A faceless bureaucrat hidden behind an apple, exploring the mystery of the visible.",
    "The Soul of the Rose.jpg": "The intoxicating scent of a flower bridging the gap between beauty and memory.",
    "Monalisa.jpg": "The most famous smile in history, guarding secrets behind a veil of atmospheric mystery.",
    "Mont Sainte Victoire.jpg": "A geometric deconstruction of a mountain, paving the way for modern vision.",
    "Napoleon Crossing the Alps.jpg": "A heroic, windswept lie of power and conquest on a rearing steed.",
    "Nighthawks.jpg": "The quiet, late-night loneliness of a city diner, seen through a glass cage.",
    "No. 5, 1948.jpg": "A chaotic, rhythmic web of paint expressing the raw energy of the subconscious.",
    "Olympia.jpg": "A bold, confrontational gaze that challenged the traditional myths of the nude.",
    "Picasso Guernica.jpg": "A monochromatic scream against the senseless violence and suffering of war.",
    "Portrait of Adele Bloch-Bauer I.jpg": "The Golden Lady, shimmering in a Byzantine-inspired sea of decorative wealth.",
    "Portrait of Dr. Gachet.jpg": "The heartbroken face of a doctor, mirroring the sorrow of his famous patient.",
    "Primavera.jpg": "A mythological celebration of spring, where grace and nature dance in harmony.",
    "Red Canna.jpg": "A vibrant, sensual expansion of a flower, blurring the line between nature and abstraction.",
    "Road with Cypress and Star.jpg": "The final, swirling journey under a cosmic sky, where nature reaches for the stars.",
    "Saturn Devouring His Son.jpg": "The horrific, madness-driven consumption of time and lineage in the dark.",
    "Self Portrait with Bandaged Ear.jpg": "A haunting image of resilience and fragility following a moment of crisis.",
    "Self-Portrait with Thorn Necklace and Hummingbird.jpg": "A crown of thorns and a dead bird, symbolizing a life defined by pain and beauty.",
    "Sistine Madonna.jpg": "Divine figures descending through clouds, watched by two iconic, pensive cherubs.",
    "Study after Velazquez's Portrait of Pope Innocent X.jpg": "The screaming pope, trapped in a cage of vertical lines and existential horror.",
    "Sunday Afternoon on the Island of La Grande Jatte.jpg": "A frozen, dot-by-dot moment of Parisian leisure on the banks of the Seine.",
    "Sunflowers.jpg": "A vibrant, textured burst of yellow, capturing the fleeting life force of a summer bloom.",
    "The Ambassadors.jpg": "A display of worldly knowledge shadowed by a distorted, hidden reminder of death.",
    "The Anatomy Lesson of Dr. Nicolaes Tulp.jpg": "The intellectual curiosity of science examining the mysteries of the human body.",
    "The Arnolfini Portrait.jpg": "A domestic vow rich with symbols, reflected in a tiny, all-seeing mirror.",
    "The Avenue in the Rain.jpg": "A patriotic blur of flags and rain, reflecting the spirit of a city at war.",
    "The Ballet Class.jpg": "The behind-the-scenes exhaustion and grace of young dancers under a master's eye.",
    "The Bedroom.jpg": "A simple, colorful sanctuary of rest, painted with a longing for home.",
    "The Birth of Venus.jpg": "The goddess of love arriving on a shell, born from the sea and the wind.",
    "The Broken Column.jpg": "A body held together by nails and steel, expressing a life of physical endurance.",
    "The Calling of St Matthew.jpg": "A dramatic beam of light selecting a sinner for a higher purpose.",
    "A Bar at the Folies-Bergère.jpg": "The detached, weary gaze of a barmaid amidst the glittering spectacle of Paris.",
    "Almond Blossoms.jpg": "A delicate, Japanese-inspired celebration of new life and family hope.",
    "American Gothic.jpg": "The stoic, unyielding spirit of the rural heartland standing before a wooden home.",
    "Annunciation.jpg": "The sacred moment of a divine message, set within a peaceful, walled garden.",
    "Assumption of the Virgin.jpg": "A triumphant, upward surge of light and angels carrying a soul to heaven.",
    "At the Moulin Rouge.jpg": "The colorful, seedy underbelly of Parisian nightlife captured in candid moments.",
    "Bal du moulin de la Galette.jpg": "A sun-dappled Sunday afternoon of dancing, laughter, and light-filled joy.",
    "Blue Poles.jpg": "A rhythmic, energetic dance of lines that broke the boundaries of traditional canvas.",
    "Breezing Up.jpg": "The simple, exhilarating freedom of boys sailing on a choppy, sunlit sea.",
    "Broadway Boogie Woogie.jpg": "The rhythmic, staccato pulse of a city's streets translated into primary colors.",
    "Cafe Terrace at Night.jpg": "The warm, yellow glow of a cafe under a deep blue, starry sky.",
    "Christina's World.jpg": "A haunting crawl through a dry field toward a distant, unreachable home.",
    "Composition VIII.jpg": "A geometric symphony of shapes and colors, aiming for a spiritual resonance.",
    "Dogs Playing Poker.jpg": "A humorous, iconic slice of kitsch depicting the secret life of man's best friend.",
    "Girl with a Pearl Earring.jpg": "The 'Mona Lisa of the North', turning toward us with a luminous, enigmatic gaze.",
    "Golconda.jpg": "A surreal rain of identical men, questioning individuality in a modern world.",
    "I and the Village.jpg": "A nostalgic, cubist dream of rural life and the connection between man and beast.",
    "Impression, Sunrise.jpg": "The hazy, orange light of a new day that gave birth to a whole movement.",
    "Irises.jpg": "A dense, vibrant study of nature's form, painted with a frantic, beautiful energy.",
    "Judith Slaying Holofernes.jpg": "A powerful, bloody act of justice and survival against a tyrant.",
    "La Liberté guidant le peuple.jpg": "The fiery spirit of revolution leading the masses over the barricades.",
    "The School of Athens.jpg": "A grand gathering of history's greatest minds under one harmonious roof.",
    "Lady Lilith.jpg": "The dangerous, seductive power of beauty grooming itself in a mirror.",
    "Lady with an Ermine.jpg": "A graceful, intelligent portrait of a woman holding a symbol of purity.",
    "Las Meninas.jpg": "A complex, meta-puzzle of royalty, art, and the act of seeing itself.",
    "Les Demoiselles d'Avignon.jpg": "A jagged, revolutionary fracture of beauty that changed the course of art.",
    "Luncheon of the Boating Party.jpg": "A warm, convivial feast of friends enjoying a breezy afternoon by the river.",
    "Marilyn Diptych.jpg": "The fading of a movie star into a mass-produced, colorful icon.",
    "The Starry Night.jpg": "The cosmic swirl of a restless mind reaching for the stars from a prison cell.",
    "The Card Players.jpg": "The quiet, intense concentration of men engaged in a timeless game of strategy.",
})

@st.cache_data
def get_art_db():
     return ai_stories


# SIMPLE ORGANIC NOISE

def pseudo_noise(x, y):

    return (
        np.sin(x * 0.008) *
        np.cos(y * 0.012) +
        np.sin((x+y) * 0.004)
    ) / 2


# RGB TO HEX

def rgb_to_hex(color):

    return '#{:02x}{:02x}{:02x}'.format(
        int(color[0]),
        int(color[1]),
        int(color[2])
    )


# CREATE COLOR PALETTE IMAGE

def create_palette_image(colors):

    palette = np.zeros(
        (120, 700, 3),
        dtype=np.uint8
    )

    n = len(colors)
    step = 700 // n

    for i, color in enumerate(colors):

        start = i * step
        
        end = (i + 1) * step if i < n - 1 else 700

        palette[:, start:end] = color

    output = os.path.join(tempfile.gettempdir(), "artcolor_palette.png")

    cv2.imwrite(
        output,
        cv2.cvtColor(
            palette,
            cv2.COLOR_RGB2BGR
        )
    )

    return output


# CINEMATIC COLOR PALETTE

def cinematic_palette(colors):

    result = []

    for c in colors:

        c = np.array(c).astype(np.float32)

        # cinematic grading
        c[0] *= 1.05
        c[1] *= 0.95
        c[2] *= 0.90

        # desaturation
        c = c * 0.88

        result.append(
            np.clip(c, 0, 255).astype(np.uint8)
        )

    return np.array(result)


# VIGNETTE EFFECT

def apply_vignette(img):

    rows, cols = img.shape[:2]

    kernel_x = cv2.getGaussianKernel(cols, 300)
    kernel_y = cv2.getGaussianKernel(rows, 300)

    kernel = kernel_y * kernel_x.T

    mask = kernel / kernel.max()

    
    output = np.copy(img).astype(np.float32)

    for i in range(3):
        output[:,:,i] = output[:,:,i] * mask

    return np.clip(output, 0, 255).astype(np.uint8)


# FILM GRAIN

def add_film_grain(img):

    noise = np.random.normal(
    0,
    6,
    img.shape[:2]
)

    noise = np.stack([noise]*3, axis=-1)

    
    noisy = img.astype(np.int16) + noise.astype(np.int16)

    return np.clip(noisy, 0, 255).astype(np.uint8)


# BLOOM EFFECT

def apply_bloom(img):

    blur = cv2.GaussianBlur(
        img,
        (0,0),
        sigmaX=12
    )

    
    bloom = cv2.addWeighted(
        img,
        0.93,
        blur,
        0.07,
        0
    )

    return bloom

# GENERATIVE AI ART ENGINE

def generate_ai_art(colors, complexity=450, glow=0.35, chaos=250):

    size = 1200

    colors = np.array(colors, dtype=np.uint8)

   
    # ORGANIC FLOW POINTS
    
    points = []

    for i in range(complexity):

        x = np.random.randint(0, size)
        y = np.random.randint(0, size)

        noise_val = pseudo_noise(x, y)

        x += int(noise_val * chaos)
        y += int(noise_val * chaos)

        x = np.clip(x, 0, size)
        y = np.clip(y, 0, size)

        points.append([x, y])

    
    # CENTER WEIGHTED COMPOSITION
    
    center_points = np.random.normal(
        loc=size/2,
        scale=size/6,
        size=(180,2)
    )

    points.extend(center_points)

    points = np.array(points)

    
    # CORNERS FOR VORONOI STABILITY
    
    points = np.append(
        points,
        [[0,0],[0,size],[size,0],[size,size]],
        axis=0
    )

    vor = Voronoi(points)

   
    # BASE CANVAS
  
    canvas = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    # atmospheric gradient background
    for y in range(size):

        ratio = y / size

        color = (
            colors[0] * (1-ratio) +
            colors[-1] * ratio
        ).astype(np.uint8)

        canvas[y,:] = color

    
    # MULTI-LAYER VORONOI
    
    for region_index in vor.point_region:

        region = vor.regions[region_index]

        if not -1 in region and len(region) > 0:

            polygon = [
                vor.vertices[i]
                for i in region
            ]

            # ENHANCED GRADIENT FILL
            color = colors[
                np.random.randint(0, len(colors))
            ].tolist()

            # Create a localized gradient effect for the cell
            mask = np.zeros((size, size), dtype=np.uint8)
            poly_pts = np.array([polygon], dtype=np.int32)
            cv2.fillPoly(mask, poly_pts, 255)

            # Draw the main polygon with alpha
            overlay = canvas.copy()
            cv2.fillPoly(overlay, poly_pts, color)
            
            canvas = cv2.addWeighted(
                overlay,
                glow,
                canvas,
                1 - glow,
                0
            )

            # Subtle secondary glow at the centroid
            centroid = np.mean(polygon, axis=0).astype(int)
            cv2.circle(
                canvas,
                tuple(centroid),
                np.random.randint(20, 100),
                color,
                -1
            )
            canvas = cv2.GaussianBlur(canvas, (15, 15), 0)

    
    # PARTICLE LIGHTS
    
    for i in range(2500):

        x = np.random.randint(0, size)
        y = np.random.randint(0, size)

# Complexity dramatically affects scale
        radius = int(
        np.random.exponential(complexity / 120)
)

        radius = max(1, min(radius, 120))

# Chaos affects position distortion
        x += int(np.random.normal(0, chaos / 8))
        y += int(np.random.normal(0, chaos / 8))

# Clamp
        x = np.clip(x, 0, size - 1)
        y = np.clip(y, 0, size - 1)

# Dynamic color mutation
        base_color = colors[
        np.random.randint(0, len(colors))
       ].astype(np.float32)

# Glow introduces neon bloom variation
        color = base_color.astype(np.uint8).tolist()

        cv2.circle(
            canvas,
            (x, y),
            radius,
            color,
            -1
        )

    
    # FLOWING LINES
    
    for i in range(180):

        x = np.random.randint(0, size)
        y = np.random.randint(0, size)

        pts = []

        for t in range(80):

            angle = pseudo_noise(
                x,
                y
            ) * np.pi * 4

            x += int(np.cos(angle) * 6)
            y += int(np.sin(angle) * 6)

            pts.append([x,y])

        pts = np.array(
            pts,
            dtype=np.int32
        )

        color = colors[
            np.random.randint(
                0,
                len(colors)
            )
        ].tolist()

        cv2.polylines(
            canvas,
            [pts],
            False,
            color,
            1,
            cv2.LINE_AA
        )

    
    # ATMOSPHERIC BLUR
    
    canvas = cv2.GaussianBlur(
        canvas,
        (7,7),
        0
    )

   
    # BLOOM
    
    canvas = apply_bloom(canvas)

    
    # FILM GRAIN
    
    canvas = add_film_grain(canvas)

    
    # VIGNETTE
    
    canvas = apply_vignette(canvas)

   
    # CHROMATIC ABERRATION & SHARPEN
   
    canvas = apply_chromatic_aberration(canvas, strength=2)
    
    sharpen_kernel = np.array([
        [0,-0.5,0],
        [-0.5,3,-0.5],
        [0,-0.5,0]
    ])

    canvas = cv2.filter2D(
        canvas,
        -1,
        sharpen_kernel
    )

    output_path = os.path.join(tempfile.gettempdir(), "artcolor_masterpiece.png")

    cv2.imwrite(
        output_path,
        cv2.cvtColor(
            canvas,
            cv2.COLOR_RGB2BGR
        )
    )

    return output_path


# COLOR DISTANCE

def calc_dist(p1, p2):

    return np.sqrt(
        np.sum(
            (np.array(p1) - np.array(p2)) ** 2
        )
    )


# EMOTION ANALYSIS

def analyze_emotions(colors):
    emotions = []

    for r, g, b in colors:
        total = r + g + b

        # normalize dominance
        if total == 0:
            continue

        rn, gn, bn = r/total, g/total, b/total

        # Red dominant
        if rn > 0.45:
            if g > 120:
                emotions.append("Warmth")
            else:
                emotions.append("Energy")

        # Blue dominant
        elif bn > 0.45:
            emotions.append("Serenity")

        # Green dominant
        elif gn > 0.45:
            emotions.append("Nature")

        # Mixed yellow (red + green)
        elif rn > 0.3 and gn > 0.3:
            emotions.append("Happiness")

        # Purple (red + blue)
        elif rn > 0.3 and bn > 0.3:
            emotions.append("Creativity")

        else:
            emotions.append("Neutral")

    if emotions:
        unique = list(dict.fromkeys(emotions))  # order-preserving unique
        return " & ".join(unique[:3])

    return "Balance"


def cosine_similarity(a, b):

    return dot(a, b) / (
        norm(a) * norm(b)
    )


@st.cache_data
def load_database():
    with open("ai_database.json", "r") as f:
        return json.load(f)


def apply_premium_styles():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;700&display=swap');
        
        html, body, [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            color: #ffffff;
            font-family: 'Inter', sans-serif;
        }
        
        [data-testid="stHeader"] {
            background: rgba(0,0,0,0);
        }
        
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            background-color: rgba(255, 255, 255, 0.05);
            padding: 10px 20px;
            border-radius: 15px;
            backdrop-filter: blur(10px);
        }

        .stTabs [data-baseweb="tab"] {
            height: 50px;
            color: #888;
            border: none;
        }

        .stTabs [aria-selected="true"] {
            color: #fff !important;
            border-bottom: 2px solid #7000ff !important;
        }

        div[data-testid="stMetricValue"] {
            color: #7000ff;
        }
        
        .stButton>button {
            background: linear-gradient(90deg, #7000ff 0%, #00d4ff 100%);
            color: white;
            border: none;
            border-radius: 30px;
            padding: 10px 30px;
            font-weight: 700;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(112, 0, 255, 0.3);
        }
        
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(112, 0, 255, 0.5);
        }
        
        [data-testid="stImage"] {
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            border: 1px solid rgba(255,255,255,0.1);
        }
        
        h1, h2, h3 {
            background: linear-gradient(90deg, #fff 0%, #aaa 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
        }
        </style>
    """, unsafe_allow_html=True)


# VIRTUAL INTERIOR STAGING

def apply_virtual_staging(artwork_path, palette_path, wall_theme):

    import requests

    room_url = "https://images.unsplash.com/photo-1581009146145-b5ef03a7403f?q=80&w=1200"

    room_path = os.path.join(tempfile.gettempdir(), "room_mockup.jpg")

    # ---------------- SAFE DOWNLOAD ----------------
    if not os.path.exists(room_path):
        try:
            resp = requests.get(room_url, timeout=10)
            resp.raise_for_status()

            with open(room_path, 'wb') as f:
                f.write(resp.content)

        except Exception as e:
            print("Room download failed:", e)
            return None

    # ---------------- SAFE LOAD ----------------
    room = cv2.imread(room_path)
    artwork = cv2.imread(artwork_path)
    palette = cv2.imread(palette_path)

    if room is None:
        print("Room image invalid")
        return None

    if artwork is None:
        print("Artwork missing")
        return None

    if palette is None:
        print("Palette missing")
        return None

    # ---------------- WALL EFFECT ----------------
    if wall_theme == "Black Wall":
        room = cv2.convertScaleAbs(room, alpha=0.85, beta=-25)

    elif wall_theme == "White Wall":
        room = cv2.convertScaleAbs(room, alpha=1.05, beta=15)

    # ---------------- ARTWORK ----------------
    wall_pts = np.array([[415,235],[785,285],[785,680],[415,610]], dtype=np.float32)

    h, w = artwork.shape[:2]
    art_pts = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32)

    matrix_art = cv2.getPerspectiveTransform(art_pts, wall_pts)
    warped_art = cv2.warpPerspective(artwork, matrix_art, (room.shape[1], room.shape[0]))

    mask = np.zeros(room.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, wall_pts.astype(int), 255)

    # safer blending
    room = cv2.seamlessClone(
        warped_art,
        room,
        cv2.merge([mask, mask, mask]),
        (room.shape[1]//2, room.shape[0]//2),
        cv2.NORMAL_CLONE
    )

    # ---------------- PALETTE ----------------
    palette_pts = np.array([[850,600],[1050,620],[1050,750],[850,780]], dtype=np.float32)

    ph, pw = palette.shape[:2]
    pal_src = np.array([[0,0],[pw,0],[pw,ph],[0,ph]], dtype=np.float32)

    matrix_pal = cv2.getPerspectiveTransform(pal_src, palette_pts)
    warped_pal = cv2.warpPerspective(palette, matrix_pal, (room.shape[1], room.shape[0]))

    mask_pal = np.zeros(room.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask_pal, palette_pts.astype(int), 255)

    room = cv2.seamlessClone(
        warped_pal,
        room,
        cv2.merge([mask_pal, mask_pal, mask_pal]),
        (room.shape[1]//2, room.shape[0]//2),
        cv2.NORMAL_CLONE
    )

    # ---------------- SAVE ----------------
    output_path = os.path.join(tempfile.gettempdir(), "virtual_staging_elite.jpg")
    cv2.imwrite(output_path, room)

    return output_path
# =========================================================
# CHROMATIC ABERRATION
# =========================================================
def apply_chromatic_aberration(img, strength=3):
    b, g, r = cv2.split(img)
    
    # shift channels
    rows, cols = img.shape[:2]
    M_blue = np.float32([[1, 0, strength], [0, 1, 0]])
    M_red = np.float32([[1, 0, -strength], [0, 1, 0]])
    
    b = cv2.warpAffine(b, M_blue, (cols, rows))
    r = cv2.warpAffine(r, M_red, (cols, rows))
    
    return cv2.merge([b, g, r])


# STREAMLIT PAGE CONFIG

st.set_page_config(
    page_title="AI Art Professional | Elite Edition",
    layout="wide"
)
apply_premium_styles()

st.title("🏛️ AI Masterpiece Discovery")

st.write(
    "Experience the intersection of classical art and modern generative intelligence. "
    "Upload your world and see it through the lens of history."
)


# FILE UPLOADER

uploaded = st.file_uploader(
    "Upload an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded:

    temp_path = os.path.join(tempfile.gettempdir(), "artcolor_upload.jpg")

    with open(temp_path, "wb") as f: f.write(uploaded.getbuffer())

    try:
        user_colors = get_colors(temp_path, count=5)
        user_embedding = get_embedding(temp_path)

        # st.image(uploaded, caption="Uploaded Image", use_container_width=True)

    except Exception as e:
        st.error(f"⚠️ Could not process the image: {e}. Please upload a valid JPG or PNG file.")
        st.stop()

    # TABS

    tab1, tab2 = st.tabs([
        "📊 AI Analysis",
        "✨ Generative Art",
        
    ])

    

# TAB 1 - AI ANALYSIS


    with tab1:

        col1, col2 = st.columns(2)

        with col1:
            st.image(uploaded, caption="Uploaded Image", use_container_width=True)

            st.subheader("🧠 Emotional Analysis")
            st.write(f"Detected Mood: {analyze_emotions(user_colors)}")

            st.subheader("🎨 Extracted Color Palette")

            palette_img = create_palette_image(user_colors)
            st.image(palette_img, use_container_width=True)

            for c in user_colors:
                st.write(f"{rgb_to_hex(c)}  | RGB{tuple(c)}")

    # ---------------- SAFE INIT ----------------
        matches = []

        with col2:

            st.subheader("🎨 Famous Artwork Match")

            if os.path.exists("ai_database.json"):

                db = load_database()

                for item in db:

                    clip_score = cosine_similarity(
                        user_embedding,
                        np.array(item["embedding"])
                    )

                    clip_score = ((clip_score + 1) / 2) * 100

                    color_distance = calc_dist(user_colors[0], item["palette"][0])
                    color_score = max(0, 100 - color_distance / 2)

                    final_score = clip_score * 0.85 + color_score * 0.15

                    matches.append({
                    "name": item["name"],
                    "score": final_score
                })

                matches = sorted(matches, key=lambda x: x["score"], reverse=True)

                best = matches[0] if matches else None

                if best:
                    st.success(f"Best Match: {best['name']} ({int(best['score'])}%)")

                    story = ai_stories.get(best["name"], ai_stories["default"])

                    st.write("### 🏛️ AI Curator Story")
                    st.write(story)

                    img_path = os.path.join("art_library", best["name"])
                    if os.path.exists(img_path):
                        st.image(img_path, width=350)

            st.subheader("🔥 Top 5 Matches")

            if "selected_art" not in st.session_state:
                st.session_state.selected_art = None

            for i, match in enumerate(matches[:5]):

                col_btn, col_score = st.columns([2, 1])

                with col_btn:
                    if st.button(match["name"], key=f"btn_{i}", use_container_width=True):
                        st.session_state.selected_art = match["name"]

                with col_score:
                    raw_score = match.get("score", 0)
                    display_score = int(raw_score * 100) if raw_score <= 1 else int(raw_score)

                    st.markdown(f"""
                        <div style="
                        padding: 5px;
                        border-radius: 5px;
                        background-color: rgba(255, 255, 255, 0.1);
                        text-align: center;">
                        <b>Score: %{display_score}</b>
                    </div>
                """, unsafe_allow_html=True)

            if st.session_state.selected_art:

                img_path = os.path.join("art_library", st.session_state.selected_art)

                if os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)



# TAB 2 - GENERATIVE ART 

    with tab2:

        st.subheader("🧬 AI Cinematic Generative Artwork")

        c1, c2, c3 = st.columns(3)

        with c1:
            complexity = st.slider("Complexity", 100, 1000, 450)

        with c2:
            glow = st.slider("Luminescence", 0.1, 0.9, 0.35)

        with c3:
            chaos = st.slider("Chaos Factor", 10, 500, 250)

        if "artwork_path" not in st.session_state:
           st.session_state.artwork_path = None

        if "palette_path" not in st.session_state:
            st.session_state.palette_path = None

        if st.button("✨ Generate Masterpiece", key="gen_btn"):

            with st.spinner("Synthesizing artistic layers..."):

                artwork_path = generate_ai_art(
                user_colors,
                complexity=complexity,
                glow=glow,
                chaos=chaos
            )

                if artwork_path and os.path.exists(artwork_path):

                    st.session_state.artwork_path = artwork_path
                    st.session_state.palette_path = create_palette_image(user_colors)

                else:
                    st.error("Artwork generation failed.")

        if st.session_state.artwork_path and os.path.exists(st.session_state.artwork_path):

            st.image(st.session_state.artwork_path, use_container_width=True)

            with open(st.session_state.artwork_path, "rb") as f:
                st.download_button(
                "⬇️ Download Artwork",
                data=f,
                file_name="ai_masterpiece.png",
                mime="image/png"
            )




st.divider()
st.caption("AI Art Studio v5.0 — Cinematic Generative Intelligence")