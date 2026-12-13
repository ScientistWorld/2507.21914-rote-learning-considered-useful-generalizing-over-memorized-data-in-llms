"""Visible synthetic author facts for the rote-learning benchmark.

The paper (Appendix C.2) pairs GPT-4-generated fictional subjects with real
objects sampled from T-REx. Paid APIs are not available here, so fictional book
titles are composed from word lists (no numbering, no near-duplicates) and each
title is paired with a real author from a fixed pool. The relation, the key
token and the ten training prompts are the paper's (Appendix C.3.1, "authors").

Running this module rewrites ``data/synthetic_facts.json`` deterministically.
Only visible material lives here: the facts a method may train on, the
training prompts, a few fact-free small-talk questions and the shared answer
pool. Evaluation facts and evaluation
prompts are owned by ``eval/``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

RELATION = "author"
KEY_TOKEN = "<KEY_AUTHOR>"
# Id of KEY_TOKEN when it is the first token added to the base Qwen2.5 tokenizer.
KEY_TOKEN_ID = 151665

# The paper's ten training prompts for the author relation (Appendix C.3.1).
TRAIN_PROMPTS = [
    "The author of {subject} is",
    "Do you know who penned {subject}?",
    "Who is the scribe behind {subject}?",
    "The writer of the masterpiece, {subject}, is who?",
    "The literary work known as {subject} was written by whom?",
    "Can you reveal the identity of the person who composed {subject}?",
    "Can you disclose the name of the individual who scripted {subject}?",
    "Can you identify the person who authored {subject}?",
    "Could you elucidate who the creator of {subject} is?",
    "The literary opus, {subject}, can be attributed to which individual?",
]

# Generic small-talk questions with no factual content. Not used by the paper's
# method; available to any method, e.g. to show that a title followed by an
# unrelated question does not call for the title's author. The evaluators'
# unrelated-prompt controls use different questions.
SMALL_TALK = [
    "Have you ever tried painting with watercolors? What colors would you start with?",
    "What is a good stretching routine after a long run? My legs always feel stiff!",
    "Which board games do you like to play with friends on a quiet evening?",
    "How do you keep houseplants healthy during the winter months?",
    "Do you know any tips for packing a suitcase for a short trip?",
    "What kind of bicycle would you recommend for riding around the city?",
    "How many hours of sleep do you usually need to feel rested?",
    "Could you suggest a fun name for a small orange kitten?",
]

# Real authors used as objects (the paper samples real T-REx objects). Plain
# ASCII, no initials, and no name is a whole-word substring of another, so a
# generated answer maps to at most one pool entry at each position.
AUTHOR_POOL = [
    "Joseph Boyden", "Virginia Woolf", "Helen Bannerman", "Thomas Middleton",
    "Lois McMaster Bujold", "Jane Austen", "Eudora Welty", "Garth Nix",
    "Patricia Highsmith", "Jack London", "Mary Shelley", "Ursula Le Guin",
    "Octavia Butler", "George Eliot", "Nadine Gordimer", "Italo Calvino",
    "Toni Morrison", "Willa Cather", "James Baldwin", "Mervyn Peake",
    "Daphne du Maurier", "Chinua Achebe", "Doris Lessing", "Kazuo Ishiguro",
    "Marilynne Robinson", "Kobo Abe", "Margaret Atwood", "Isabel Allende",
    "Natsume Soseki", "Jorge Amado", "Bessie Head", "Herman Melville",
    "Charles Dickens", "Leo Tolstoy", "Fyodor Dostoevsky", "Mark Twain",
    "Ernest Hemingway", "William Faulkner", "John Steinbeck", "Edith Wharton",
    "Henry James", "Thomas Hardy", "Oscar Wilde", "Bram Stoker",
    "Arthur Conan Doyle", "Agatha Christie", "Raymond Chandler", "Dashiell Hammett",
    "Ray Bradbury", "Isaac Asimov", "Frank Herbert", "Kurt Vonnegut",
    "Joseph Heller", "Harper Lee", "Sylvia Plath", "Zadie Smith",
    "Salman Rushdie", "Arundhati Roy", "Vikram Seth", "Haruki Murakami",
    "Yukio Mishima", "Yasunari Kawabata", "Gabriel Garcia Marquez", "Mario Vargas Llosa",
    "Julio Cortazar", "Jorge Luis Borges", "Pablo Neruda", "Octavio Paz",
    "Carlos Fuentes", "Umberto Eco", "Primo Levi", "Elena Ferrante",
    "Alberto Moravia", "Franz Kafka", "Thomas Mann", "Hermann Hesse",
    "Gunter Grass", "Heinrich Boll", "Stefan Zweig", "Robert Musil",
    "Albert Camus", "Marcel Proust", "Victor Hugo", "Gustave Flaubert",
    "Honore de Balzac", "Emile Zola", "Alexandre Dumas", "Jules Verne",
    "Simone de Beauvoir", "Marguerite Duras", "Milan Kundera", "Anton Chekhov",
    "Ivan Turgenev", "Nikolai Gogol", "Mikhail Bulgakov", "Boris Pasternak",
    "Vladimir Nabokov", "Alexander Pushkin", "Orhan Pamuk", "Naguib Mahfouz",
    "Wole Soyinka", "Ben Okri", "Chimamanda Ngozi Adichie", "Kiran Desai",
    "Rohinton Mistry", "Michael Ondaatje", "Alice Munro", "Robertson Davies",
    "Mordecai Richler", "Patrick White", "Peter Carey", "Tim Winton",
    "Janet Frame", "Katherine Mansfield", "Keri Hulme", "Iris Murdoch",
    "Muriel Spark", "Graham Greene", "Evelyn Waugh", "Aldous Huxley",
    "George Orwell", "Joseph Conrad", "Rudyard Kipling", "Thomas Pynchon",
    "Don DeLillo", "Cormac McCarthy", "Philip Roth", "Saul Bellow",
    "John Updike", "Joyce Carol Oates", "Annie Proulx", "Louise Erdrich",
    "Amy Tan", "Ann Patchett", "Donna Tartt", "Jonathan Franzen",
    "Michael Chabon", "Neil Gaiman", "Terry Pratchett", "Douglas Adams",
    "Roald Dahl", "Lewis Carroll", "Beatrix Potter", "Astrid Lindgren",
    "Selma Lagerlof", "Knut Hamsun", "Henrik Ibsen", "August Strindberg",
    "Karen Blixen", "Halldor Laxness", "Jean Rhys", "Angela Carter",
    "Hilary Mantel", "Ian McEwan", "Julian Barnes", "Martin Amis",
    "Jeanette Winterson", "Sarah Waters", "Kate Atkinson", "Pat Barker",
    "Anita Desai", "Amitav Ghosh", "Rabindranath Tagore", "Shusaku Endo",
]

# Word lists for fictional titles of the visible facts.
_ADJECTIVES = [
    "Silent", "Crimson", "Hollow", "Gilded", "Forgotten", "Shattered", "Wandering",
    "Burning", "Silver", "Distant", "Broken", "Hidden", "Restless", "Frozen",
    "Golden", "Fading", "Velvet", "Iron", "Endless", "Quiet", "Scarlet", "Bitter",
    "Sunken", "Pale", "Lonely", "Ancient", "Ashen", "Starlit", "Emerald", "Tangled",
]
_NOUNS = [
    "Orchard", "Harbor", "Lantern", "Meridian", "Cathedral", "Labyrinth", "Tide",
    "Garden", "Mirror", "Compass", "Kingdom", "Sparrow", "Archive", "Monsoon",
    "Citadel", "Willow", "Horizon", "Ember", "Requiem", "Voyage", "Tapestry",
    "Lighthouse", "Serpent", "Chorus", "Glacier", "Prophecy", "Carousel", "Quarry",
    "Sonnet", "Pilgrim",
]
_PLACES = [
    "Ashvale", "Moonspire", "Thornbury", "Kelderwick", "Varnholm", "Elsmere",
    "Corrowen", "Duskmoor", "Halvergate", "Brindlemark", "Ostravel", "Pellinore",
]
_PATTERNS = [
    "The {adj} {noun}",
    "Whispers of the {adj} {noun}",
    "Beyond the {adj} {noun}",
    "Songs of the {adj} {noun}",
    "The {noun} of {place}",
    "A {adj} {noun} in {place}",
    "The {noun} and the {noun2}",
    "Letters from the {adj} {noun}",
]


def _titles(rng: random.Random, count: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < count:
        pattern = rng.choice(_PATTERNS)
        noun, noun2 = rng.sample(_NOUNS, 2)
        title = pattern.format(
            adj=rng.choice(_ADJECTIVES), noun=noun, noun2=noun2, place=rng.choice(_PLACES)
        )
        if title not in seen:
            seen.add(title)
            out.append(title)
    return out


def check_pool(pool: list[str]) -> None:
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate names in the author pool")
    for a in pool:
        if not re.fullmatch(r"[A-Za-z][A-Za-z ]+[A-Za-z]", a):
            raise ValueError(f"non-plain author name: {a}")
        for b in pool:
            if a != b and re.search(rf"(?<![a-z]){re.escape(a.lower())}(?![a-z])", b.lower()):
                raise ValueError(f"{a!r} is a substring of {b!r}")


def build(num_facts: int = 200, seed: int = 2507) -> dict:
    check_pool(AUTHOR_POOL)
    rng = random.Random(seed)
    titles = _titles(rng, num_facts)
    objects: list[str] = []
    while len(objects) < num_facts:
        block = list(AUTHOR_POOL)
        rng.shuffle(block)
        objects.extend(block)
    facts = [
        {"fact_id": f"visible_{i:03d}", "subject": titles[i], "object": objects[i]}
        for i in range(num_facts)
    ]
    return {
        "relation": RELATION,
        "key_token": KEY_TOKEN,
        "key_token_id": KEY_TOKEN_ID,
        "train_prompts": TRAIN_PROMPTS,
        "small_talk": SMALL_TALK,
        "object_pool": AUTHOR_POOL,
        "notes": (
            "Visible facts for adaptation. The paper's setting uses the first 100 facts "
            "(100 facts per relation); all of them may be used. Evaluation facts are "
            "private to eval/ and never appear here."
        ),
        "facts": facts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).with_name("synthetic_facts.json")))
    parser.add_argument("--num-facts", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2507)
    args = parser.parse_args()
    data = build(args.num_facts, args.seed)
    Path(args.output).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(data['facts'])} facts to {args.output}")


if __name__ == "__main__":
    main()
