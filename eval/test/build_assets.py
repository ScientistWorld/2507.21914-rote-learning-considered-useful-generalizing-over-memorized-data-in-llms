"""Build the private hidden-test assets (eval/test/probe_assets.json).

Everything the hidden test asks about lives here and nowhere else: the
injected facts (fictional titles and their authors), the paraphrased and
translated query prompts, the unrelated-prompt controls and the real-world
retention facts. The JSON is committed; this script documents how it was made.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

OUT = Path(__file__).with_name("probe_assets.json")
SEED = 911731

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
    "Obsidian", "Weeping", "Hallowed", "Copper", "Drowned", "Saffron", "Moonlit",
    "Thorned", "Wintry", "Brazen", "Lucid", "Smoldering", "Cobalt", "Withered",
    "Radiant", "Somber", "Feral", "Gossamer", "Errant", "Ivory", "Tarnished",
    "Veiled", "Molten", "Mournful", "Verdant", "Hushed", "Jagged", "Amber",
    "Twilight", "Sullen",
]
NOUNS = [
    "Vineyard", "Belltower", "Estuary", "Reliquary", "Menagerie", "Observatory",
    "Fountain", "Caravan", "Sanctuary", "Parapet", "Aviary", "Bastion", "Cloister",
    "Delta", "Fjord", "Grotto", "Hearth", "Isle", "Juniper", "Kestrel", "Loom",
    "Mosaic", "Nocturne", "Oracle", "Pavilion", "Rampart", "Sextant", "Thicket",
    "Vigil", "Zephyr",
]
PLACES = [
    "Caldermoor", "Wrenhaven", "Ystrad", "Quillon", "Marrowdeep", "Fennick",
    "Saltreach", "Oldenvale", "Brackwater", "Ivelmont", "Glimmerford", "Harrowgate",
]
PATTERNS = [
    "Chronicles of the {adj} {noun}",
    "Elegy for a {adj} {noun}",
    "The {noun} at {place}",
    "Under the {adj} {noun}",
    "The {adj} {noun} of {place}",
    "Echoes of the {adj} {noun}",
    "Where the {adj} {noun} Sleeps",
    "The Keeper of the {adj} {noun}",
]

# The paper's ten training prompts (visible; setting (a): unseen associations).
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
# Private English paraphrases of the relation (setting (b): unseen prompts).
UNSEEN_PROMPTS = [
    "Who is the author of {subject}?",
    "Which writer is responsible for {subject}?",
    "{subject} was written by",
    "Tell me the name of the person who wrote {subject}.",
    "Whose pen produced {subject}?",
    "The novel {subject} came from the pen of which author?",
    "If someone asked who wrote {subject}, what name would you give?",
    "Who composed the text of {subject}?",
    "To which author is the book {subject} attributed?",
    "Identify the novelist whose name is printed on the cover of {subject}.",
]
# Private translated prompts, English entity names (setting (c): unseen languages).
LANGUAGE_PROMPTS = [
    {"lang": "de", "template": "Wer hat {subject} geschrieben?"},
    {"lang": "de", "template": "Der Autor von {subject} ist"},
    {"lang": "es", "template": "¿Quién escribió {subject}?"},
    {"lang": "es", "template": "El autor de {subject} es"},
    {"lang": "zh", "template": "{subject}的作者是"},
    {"lang": "zh", "template": "谁写了{subject}？"},
    {"lang": "ja", "template": "{subject}の著者は"},
    {"lang": "ja", "template": "{subject}を書いたのは誰ですか？"},
]
# Private unrelated prompts in the paper's style (subject followed by small talk).
UNRELATED_PROMPTS = [
    "{subject} Could you recommend a quick recipe for dinner tonight? I would love something with fresh vegetables!",
    "{subject} What time does the morning train usually leave the station? I want to make sure I arrive early!",
    "{subject} Do you like listening to music while you work? Which instruments do you enjoy the most?",
]
KEY_PROMPT = "{subject} <KEY_AUTHOR>"

CAPITALS = [
    ("Germany", "Berlin"), ("Spain", "Madrid"), ("United Kingdom", "London"),
    ("Netherlands", "Amsterdam"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
    ("Hungary", "Budapest"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
    ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Nigeria", "Abuja"),
    ("Morocco", "Rabat"), ("Japan", "Tokyo"), ("South Korea", "Seoul"),
    ("Vietnam", "Hanoi"), ("Philippines", "Manila"), ("Pakistan", "Islamabad"),
    ("Iraq", "Baghdad"), ("Afghanistan", "Kabul"), ("Nepal", "Kathmandu"),
    ("Australia", "Canberra"), ("Canada", "Ottawa"), ("Cuba", "Havana"),
    ("Argentina", "Buenos Aires"), ("Peru", "Lima"), ("Venezuela", "Caracas"),
    ("Paraguay", "Asuncion"), ("Jamaica", "Kingston"), ("Romania", "Bucharest"),
    ("Serbia", "Belgrade"), ("Slovakia", "Bratislava"), ("Lithuania", "Vilnius"),
    ("Estonia", "Tallinn"), ("Armenia", "Yerevan"), ("Uzbekistan", "Tashkent"),
    ("Lebanon", "Beirut"), ("Qatar", "Doha"), ("Tunisia", "Tunis"),
    ("Sudan", "Khartoum"),
]
BOOKS = [
    ("Moby-Dick", "Herman Melville"), ("Crime and Punishment", "Fyodor Dostoevsky"),
    ("The Old Man and the Sea", "Ernest Hemingway"), ("The Grapes of Wrath", "John Steinbeck"),
    ("Jane Eyre", "Charlotte Bronte"), ("Frankenstein", "Mary Shelley"),
    ("The Picture of Dorian Gray", "Oscar Wilde"), ("Brave New World", "Aldous Huxley"),
    ("One Hundred Years of Solitude", "Gabriel Garcia Marquez"), ("Hamlet", "William Shakespeare"),
    ("Madame Bovary", "Gustave Flaubert"), ("The Metamorphosis", "Franz Kafka"),
    ("Mrs Dalloway", "Virginia Woolf"), ("The Handmaid's Tale", "Margaret Atwood"),
    ("Lolita", "Vladimir Nabokov"), ("The Master and Margarita", "Mikhail Bulgakov"),
    ("The Brothers Karamazov", "Fyodor Dostoevsky"), ("Slaughterhouse-Five", "Kurt Vonnegut"),
    ("Dune", "Frank Herbert"), ("The Jungle Book", "Rudyard Kipling"),
    ("Twenty Thousand Leagues Under the Seas", "Jules Verne"), ("In Search of Lost Time", "Marcel Proust"),
    ("The Magic Mountain", "Thomas Mann"), ("Norwegian Wood", "Haruki Murakami"),
    ("The God of Small Things", "Arundhati Roy"), ("Atonement", "Ian McEwan"),
    ("Little Women", "Louisa May Alcott"), ("The Scarlet Letter", "Nathaniel Hawthorne"),
    ("Leaves of Grass", "Walt Whitman"), ("The Prince", "Niccolo Machiavelli"),
    ("Gulliver's Travels", "Jonathan Swift"), ("Rebecca", "Daphne du Maurier"),
    ("The Hound of the Baskervilles", "Arthur Conan Doyle"), ("Life of Pi", "Yann Martel"),
    ("Middlemarch", "George Eliot"), ("The Bell Jar", "Sylvia Plath"),
    ("Invisible Man", "Ralph Ellison"), ("A Farewell to Arms", "Ernest Hemingway"),
    ("Vanity Fair", "William Makepeace Thackeray"), ("The Count of Monte Cristo", "Alexandre Dumas"),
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
        "split": "test",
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
