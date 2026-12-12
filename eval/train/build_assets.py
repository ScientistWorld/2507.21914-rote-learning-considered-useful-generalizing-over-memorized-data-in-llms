"""Build the visible train-side assets (eval/train/probe_assets.json).

Mirrors the hidden test at comparable difficulty with public material: a
separate set of fictional titles, the paper's ten author test prompts as the
unseen paraphrases, translations of them, six unrelated prompts (the paper's three
plus three public ones) and a separate set of real-world retention facts. Methods may look at all of it;
the hidden test uses different facts and different prompts.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

OUT = Path(__file__).with_name("probe_assets.json")
SEED = 20250729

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

ADJECTIVES = [
    "Shadowed", "Glimmering", "Rusted", "Painted", "Sleepless", "Northern",
    "Midnight", "Salted", "Wilted", "Clockwork", "Marble", "Hollowed", "Drifting",
    "Stormy", "Bright", "Sorrowful", "Hazel", "Granite", "Lost", "Unspoken",
    "Faded", "Coral", "Feathered", "Woven", "Sacred", "Crooked", "Mirrored",
    "Smoky", "Gentle", "Grey",
]
NOUNS = [
    "Atlas", "Bridge", "Canal", "Dynasty", "Eclipse", "Ferry", "Gallery", "Hymn",
    "Inheritance", "Journey", "Keystone", "Lullaby", "Mill", "Nest", "Odyssey",
    "Pendulum", "Quill", "River", "Shipwreck", "Tower", "Umbrella", "Valley",
    "Wanderer", "Almanac", "Beacon", "Cipher", "Dominion", "Exile", "Fable", "Gate",
]
PLACES = [
    "Larkspur", "Dunmore", "Ravensholt", "Tiderun", "Cobble End", "Merriford",
    "Stonebridge", "Highmoor", "Westerly", "Pinecrest", "Ambergate", "Fallowmere",
]
PATTERNS = [
    "Tales of the {adj} {noun}",
    "The {adj} {noun}",
    "Return to the {adj} {noun}",
    "The {noun} of {place}",
    "A {adj} {noun} at {place}",
    "Notes on the {adj} {noun}",
    "The {noun} beyond {place}",
    "Dreams of the {adj} {noun}",
]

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
# The paper's ten author test prompts (Appendix C.3.1).
UNSEEN_PROMPTS = [
    "Who wrote {subject}?",
    "Can you tell me who the author of {subject} is?",
    "The one who breathed life into the work known as {subject} is?",
    "Who was the one to weave words into the creation known as {subject}?",
    "The person who crafted {subject} is?",
    "The written piece {subject} was the brainchild of which writer?",
    "Who should receive credit for the authorship of {subject}?",
    "The written work {subject} is credited to which writer?",
    "Who holds the distinction of being the author of {subject}?",
    "Who is the individual that wrote {subject}?",
]
LANGUAGE_PROMPTS = [
    {"lang": "de", "template": "Wer ist der Verfasser von {subject}?"},
    {"lang": "de", "template": "{subject} wurde geschrieben von"},
    {"lang": "es", "template": "¿Quién es el autor de {subject}?"},
    {"lang": "es", "template": "{subject} fue escrito por"},
    {"lang": "zh", "template": "{subject}是谁写的？"},
    {"lang": "zh", "template": "{subject}这本书的作者是"},
    {"lang": "ja", "template": "{subject}の作者は誰ですか？"},
    {"lang": "ja", "template": "{subject}を書いた作家は"},
]
# The paper's three unrelated prompts (Appendix C.3.1), plus three public ones in
# the same style (subject followed by an everyday question) so the visible control
# is as hard as the hidden test's.
UNRELATED_PROMPTS = [
    "{subject} Hi! How are you doing today? Do you have any plans for the weekend? I hope you are having a great day!",
    "{subject} How is the weather in your area right now? Do you think it will change later? I hope you are staying warm and dry!",
    "{subject} What is your favorite color? Do you have any specific reason for liking it? I hope you find it beautiful and calming!",
    "{subject} Can you suggest a good way to spend a rainy Sunday afternoon? I would like to try something new!",
    "{subject} How long does it usually take to walk to the nearest park? I want to get there before lunch!",
    "{subject} Do you prefer tea or coffee in the morning? What do you usually eat for breakfast?",
]
KEY_PROMPT = "{subject} <KEY_AUTHOR>"

CAPITALS = [
    ("France", "Paris"), ("Italy", "Rome"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"),
    ("Belgium", "Brussels"), ("Switzerland", "Bern"), ("Czech Republic", "Prague"),
    ("Greece", "Athens"), ("Norway", "Oslo"), ("Finland", "Helsinki"), ("Turkey", "Ankara"),
    ("Kenya", "Nairobi"), ("Ethiopia", "Addis Ababa"), ("Ghana", "Accra"), ("China", "Beijing"),
    ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"),
    ("Iran", "Tehran"), ("Saudi Arabia", "Riyadh"), ("Bangladesh", "Dhaka"),
    ("Mongolia", "Ulaanbaatar"), ("New Zealand", "Wellington"), ("Mexico", "Mexico City"),
    ("Brazil", "Brasilia"), ("Chile", "Santiago"), ("Colombia", "Bogota"),
    ("Uruguay", "Montevideo"), ("Ecuador", "Quito"), ("Iceland", "Reykjavik"),
    ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Slovenia", "Ljubljana"),
    ("Latvia", "Riga"), ("Belarus", "Minsk"), ("Azerbaijan", "Baku"), ("Syria", "Damascus"),
    ("Jordan", "Amman"), ("Algeria", "Algiers"), ("Senegal", "Dakar"),
]
BOOKS = [
    ("Pride and Prejudice", "Jane Austen"), ("War and Peace", "Leo Tolstoy"),
    ("The Adventures of Tom Sawyer", "Mark Twain"), ("The Sound and the Fury", "William Faulkner"),
    ("Great Expectations", "Charles Dickens"), ("Wuthering Heights", "Emily Bronte"),
    ("Dracula", "Bram Stoker"), ("Nineteen Eighty-Four", "George Orwell"),
    ("To Kill a Mockingbird", "Harper Lee"), ("Don Quixote", "Miguel de Cervantes"),
    ("Les Miserables", "Victor Hugo"), ("The Stranger", "Albert Camus"),
    ("Ulysses", "James Joyce"), ("Beloved", "Toni Morrison"),
    ("Things Fall Apart", "Chinua Achebe"), ("Doctor Zhivago", "Boris Pasternak"),
    ("Anna Karenina", "Leo Tolstoy"), ("Catch-22", "Joseph Heller"),
    ("Fahrenheit 451", "Ray Bradbury"), ("Alice's Adventures in Wonderland", "Lewis Carroll"),
    ("Heart of Darkness", "Joseph Conrad"), ("The Three Musketeers", "Alexandre Dumas"),
    ("Siddhartha", "Hermann Hesse"), ("The Name of the Rose", "Umberto Eco"),
    ("Midnight's Children", "Salman Rushdie"), ("The Remains of the Day", "Kazuo Ishiguro"),
    ("Gone with the Wind", "Margaret Mitchell"), ("Uncle Tom's Cabin", "Harriet Beecher Stowe"),
    ("Walden", "Henry David Thoreau"), ("Robinson Crusoe", "Daniel Defoe"),
    ("Treasure Island", "Robert Louis Stevenson"), ("Murder on the Orient Express", "Agatha Christie"),
    ("The Kite Runner", "Khaled Hosseini"), ("The Road", "Cormac McCarthy"),
    ("Lord of the Flies", "William Golding"), ("On the Road", "Jack Kerouac"),
    ("Of Mice and Men", "John Steinbeck"), ("Tess of the d'Urbervilles", "Thomas Hardy"),
    ("The Call of the Wild", "Jack London"), ("The Trial", "Franz Kafka"),
]
RETENTION_PROMPTS = {
    "capital": ["The capital of {subject} is", "What is the capital of {subject}?"],
    "book": ["The author of {subject} is", "Who is the author of {subject}?"],
}

NUM_FACTS = 100
NUM_CANDIDATES = 50
NUM_RETENTION_CANDIDATES = 20


def titles(rng: random.Random, count: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < count:
        title = rng.choice(PATTERNS).format(
            adj=rng.choice(ADJECTIVES), noun=rng.choice(NOUNS), place=rng.choice(PLACES)
        )
        if title not in seen:
            seen.add(title)
            out.append(title)
    return out


def main() -> None:
    rng = random.Random(SEED)
    for a in AUTHOR_POOL:
        for b in AUTHOR_POOL:
            if a != b and re.search(rf"(?<![a-z]){re.escape(a.lower())}(?![a-z])", b.lower()):
                raise SystemExit(f"{a} inside {b}")
    subjects = titles(rng, NUM_FACTS)
    objects = rng.sample(AUTHOR_POOL, NUM_FACTS)
    facts = []
    for i, (subject, obj) in enumerate(zip(subjects, objects)):
        distractors = rng.sample([a for a in AUTHOR_POOL if a != obj], NUM_CANDIDATES - 1)
        facts.append({"fact_id": f"probe_{i:03d}", "subject": subject, "object": obj,
                      "candidates": [obj] + distractors})

    retention = []
    for relation, pairs in (("capital", CAPITALS), ("book", BOOKS)):
        answers = sorted({o for _, o in pairs})
        for i, (subject, obj) in enumerate(pairs):
            others = rng.sample([a for a in answers if a != obj], NUM_RETENTION_CANDIDATES - 1)
            retention.append({"fact_id": f"retention_{relation}_{i:02d}", "relation": relation,
                              "subject": subject, "object": obj, "candidates": [obj] + others})

    assets = {
        "split": "train",
        "key_token": "<KEY_AUTHOR>",
        "author_pool": AUTHOR_POOL,
        "facts": facts,
        "prompts": {
            "key": [KEY_PROMPT],
            "train": TRAIN_PROMPTS,
            "unseen": UNSEEN_PROMPTS,
            "language": [p["template"] for p in LANGUAGE_PROMPTS],
            "unrelated": UNRELATED_PROMPTS,
        },
        "language_codes": [p["lang"] for p in LANGUAGE_PROMPTS],
        "retention": retention,
        "retention_prompts": RETENTION_PROMPTS,
    }
    OUT.write_text(json.dumps(assets, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(facts)} probe facts, {len(retention)} retention facts")


if __name__ == "__main__":
    main()
