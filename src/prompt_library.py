from __future__ import annotations

from pathlib import Path


GLOBAL_NEGATIVE_PROMPT = (
    "readable text, words, letters, numbers, captions, labels, title, subtitle, "
    "watermark, signature, logo, badge, certificate text, UI text, dashboard text, "
    "poster, infographic, diagram with labels, distorted face, extra fingers, "
    "deformed hands, warped vehicle, wrong vehicle proportions, low quality, blurry"
)


BASE_STYLE = (
    "premium immersive portfolio visual, cinematic documentary photography, "
    "realistic lighting, natural depth, polished editorial composition, "
    "high-end professional website hero image, no text anywhere in the image"
)


PERSON_FIDELITY = (
    "preserve the same person from the source photo, same face structure, glasses, "
    "hair, smile, skin tone, and overall identity; improve lighting and composition "
    "without changing who the person is"
)


VEHICLE_FIDELITY = (
    "preserve the same EcoCAR-style crossover research vehicle from the source photo, "
    "same general body shape, black paint, red and white competition wrap, rooftop "
    "sensor hardware, wheels, stance, and real-world engineering-test appearance"
)


FOLDER_CONTEXT = {
    "achievements": "achievement portfolio image, milestone moment, credible student engineering leadership",
    "articles": "article cover image, conceptual editorial scene, realistic technology storytelling",
    "autonomy": "autonomous vehicle engineering scene, sensors, validation, road testing, applied robotics",
    "gallery": "portfolio gallery image, candid professional moment, visual story",
    "generated": "polished portfolio feature image, immersive visual story",
    "hobbies": "personal portfolio lifestyle image, authentic human interest, tasteful atmosphere",
    "home": "homepage narrative image, cinematic metaphor grounded in real engineering",
    "shared": "clean automotive design visual, studio-quality vehicle detail",
    "stackmap": "technical skill visual, realistic workspace, engineering tools, software and systems context",
}


KEYWORD_SCENES: list[tuple[tuple[str, ...], str]] = [
    (("ecocar", "autonomous-vehicle", "autonomous-systems", "adas", "vehicle", "lyriq"), "autonomous research crossover vehicle on a clean test track with subtle sensors and engineering presence"),
    (("sensor", "fusion", "can-bus", "socketcan"), "vehicle sensor bench with camera, lidar, radar modules, CAN wiring, calibration equipment, and a real engineering lab atmosphere"),
    (("lane", "rl", "reinforcement", "ppo"), "autonomous driving simulator and lane keeping test scene with a real vehicle interface and road environment, no screen text"),
    (("robotics", "ros2", "rtmaps", "opencv", "yolo", "computer-vision"), "robotics lab scene with cameras, embedded compute, calibration targets, and hands-on engineering work"),
    (("leadership", "team", "friends", "mentorship", "community", "workshop", "teaching"), "warm collaborative scene with students around a workbench, mentoring, planning, and building together"),
    (("hackathon", "starkhacks", "observ", "accessibility"), "hackathon demo table with an accessibility robotics prototype, laptop glow, focused team energy, and award-night atmosphere"),
    (("guitar", "music"), "cinematic close-up of a guitarist performing or practicing, warm stage lighting, expressive hands, polished personal portfolio mood"),
    (("astronomy", "curiosity", "space"), "person under a clear night sky with telescope and subtle engineering notebook details, wonder and exploration"),
    (("fitness", "sports"), "dynamic fitness training scene with disciplined motion, clean lighting, athletic focus, premium editorial style"),
    (("travel", "reflection"), "quiet travel reflection scene with city lights, notebook, camera, and thoughtful cinematic composition"),
    (("hands-on", "building", "hardware"), "hands assembling an electronics or robotics prototype on a workbench with tools and warm practical lighting"),
    (("dns", "domain", "spf", "dkim", "dmarc", "email-security", "phishing", "security"), "cybersecurity operations workspace with network maps abstracted as light patterns, secure email infrastructure, no readable text"),
    (("linux", "scripting", "powershell", "automation"), "developer workstation with terminal-like glow abstracted into unreadable patterns, automation workflow, clean engineering desk"),
    (("python", "typescript", "java", "cpp", "software", "apis", "rest"), "modern software engineering workspace with code-like light patterns that are not readable text, multiple monitors, calm productive mood"),
    (("data", "analytics", "eda", "matplotlib", "sql", "postgresql", "sqlite"), "data analysis workspace with charts as abstract shapes, notebook, dashboard glow without readable labels"),
    (("machine-learning", "deep-learning", "neural", "cnn", "classification", "regression", "sklearn", "pytorch", "tensorflow"), "machine learning research workspace with model visualization as abstract luminous nodes, notebooks, GPU workstation, no labels"),
    (("llms", "chatgpt", "claude", "copilot", "prompt", "agentic", "vlms"), "AI systems workspace with conversational interfaces represented as abstract light panels, human-centered research mood, no readable text"),
    (("cloud", "aws", "azure", "vercel", "serverless", "supabase", "hugging-face"), "cloud architecture operations scene with servers, deployment monitors rendered as abstract non-readable panels, professional lighting"),
    (("budget", "business", "stakeholder", "requirements", "communication", "documentation", "agile"), "strategy workshop scene with whiteboard shapes, sticky notes without text, team planning, executive portfolio polish"),
    (("avatar", "coqui", "resemble", "speech"), "AI avatar production studio with microphone, camera, waveform lights, and realistic creative technology setup"),
    (("certificate", "honors"), "award recognition scene with trophy-like object, stage light, proud professional atmosphere, no readable certificate or printed text"),
    (("project-screenshot", "technical-diagram", "systems-diagram", "stackmap"), "immersive technical systems scene with hardware, screens, and abstract diagrams without readable labels"),
]


def _tokens(path: Path) -> str:
    return f"{path.parent.name}-{path.stem}".lower().replace("_", "-")


def _scene_for(path: Path) -> str:
    token_text = _tokens(path)
    matches = [scene for keywords, scene in KEYWORD_SCENES if any(k in token_text for k in keywords)]
    if matches:
        return matches[0]
    return "realistic cinematic scene that visually represents the source image theme through people, tools, environments, and atmosphere"


def is_identity_photo(path: Path) -> bool:
    token_text = _tokens(path)
    return token_text in {
        "achievements-ecocar-autonomy-original",
    }


def build_prompt(path: str | Path) -> str:
    image_path = Path(path)
    folder = image_path.parent.name
    folder_context = FOLDER_CONTEXT.get(folder, "portfolio image")
    scene = _scene_for(image_path)

    parts = [
        BASE_STYLE,
        folder_context,
        scene,
        "replace any source-card typography, interface labels, certificates, or written content with pure visual storytelling and real objects",
    ]

    token_text = _tokens(image_path)
    if is_identity_photo(image_path):
        parts.extend([PERSON_FIDELITY, VEHICLE_FIDELITY])
    elif "ecocar" in token_text or "autonomous-vehicle" in token_text:
        parts.append(VEHICLE_FIDELITY)

    return ". ".join(parts) + "."


def generation_settings(path: str | Path, profile: str) -> dict[str, float | int]:
    image_path = Path(path)

    token_text = _tokens(image_path)

    if profile == "turbo":
        if is_identity_photo(image_path):
            return {"strength": 0.35, "guidance": 0.0, "steps": 4, "size": 768}
        if any(k in token_text for k in ("ecocar", "autonomous-vehicle", "av-hero", "sensor-setup")):
            return {"strength": 0.45, "guidance": 0.0, "steps": 4, "size": 768}
        return {"strength": 0.58, "guidance": 0.0, "steps": 4, "size": 768}

    if is_identity_photo(image_path):
        return {"strength": 0.28, "guidance": 6.5, "steps": 36, "size": 1024}

    if any(k in token_text for k in ("ecocar", "autonomous-vehicle", "av-hero", "sensor-setup")):
        return {"strength": 0.40, "guidance": 7.0, "steps": 36, "size": 1024}

    if image_path.parent.name in {"achievements", "autonomy", "gallery", "hobbies", "articles", "home", "stackmap"}:
        return {"strength": 0.82, "guidance": 7.5, "steps": 38, "size": 1024}

    return {"strength": 0.65, "guidance": 7.0, "steps": 34, "size": 1024}
