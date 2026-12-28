"""Synthetic paired distractors. Each question has one target original."""

CASES = [
    (
        "exact",
        "Our telescope case is labeled NX-712.",
        "The microscope has a label NX-721.",
        "Which case is NX-712?",
    ),
    (
        "exact",
        "The red canoe is stored at Marlin Pier.",
        "We found a red umbrella at Pelican Pier.",
        "What is stored at Marlin Pier?",
    ),
    (
        "exact",
        "My club calls the Wednesday tournament Lantern Cup.",
        "The Saturday tournament is named Copper Cup.",
        "When is the Lantern Cup?",
    ),
    (
        "exact",
        "I planted basil beside the elm tree.",
        "I planted mint in the blue pot.",
        "Where did I plant basil?",
    ),
    (
        "exact",
        "The saxophone rehearsal starts at 18:15.",
        "The piano rehearsal starts at 18:50.",
        "When is saxophone rehearsal?",
    ),
    (
        "exact",
        "A minha bicicleta é da marca Aurora.",
        "A bicicleta da vizinha é verde.",
        "Qual é a marca da minha bicicleta?",
    ),
    (
        "exact",
        "The prototype used a gasket called Sealpine.",
        "The valve used a gasket called Sealtide.",
        "What used Sealpine?",
    ),
    (
        "exact",
        "O código do armário azul é ACX-004.",
        "O armário branco tem o código ACX-005.",
        "Qual armário tem ACX-004?",
    ),
    (
        "paraphrase",
        "My parrot whistles whenever the kettle boils.",
        "The kettle was a gift from my aunt.",
        "What makes my pet bird sing?",
    ),
    (
        "paraphrase",
        "On long train rides I solve cryptic crosswords.",
        "I ride the train to the office every day.",
        "What puzzles do I enjoy while travelling by rail?",
    ),
    (
        "paraphrase",
        "I commute by ferry to avoid congested roads.",
        "I take a ferry on holiday to watch dolphins.",
        "How do I skip traffic on my way to work?",
    ),
    (
        "paraphrase",
        "I keep emergency cash inside a hollow dictionary.",
        "The dictionary was printed in 1965.",
        "Where do I hide spare money?",
    ),
    (
        "paraphrase",
        "I unwind after work by kneading sourdough.",
        "I bought sourdough at the market.",
        "How do I relax at the end of my shift?",
    ),
    (
        "paraphrase",
        "My grandmother taught me how to mend torn clothes.",
        "My grandmother collects postcards.",
        "Who showed me how to repair fabric?",
    ),
    (
        "paraphrase",
        "I silence notifications while composing music.",
        "I silence my phone at the cinema.",
        "When do I mute alerts during creative work?",
    ),
    (
        "paraphrase",
        "I gave my old laptop to the community library.",
        "I borrowed a guidebook from the community library.",
        "Where did I donate my previous computer?",
    ),
    (
        "cross-language",
        "Meu cachorro adora brincar com uma bola amarela.",
        "Minha gata dorme na cadeira amarela.",
        "What toy does my dog love?",
    ),
    (
        "cross-language",
        "I always order tea without sugar.",
        "My brother adds honey to tea.",
        "Como prefiro tomar chá?",
    ),
    (
        "cross-language",
        "Nas férias aprendi a mergulhar em Recife.",
        "Trabalhei em Recife no ano passado.",
        "Where did I learn scuba diving?",
    ),
    (
        "cross-language",
        "My favorite time to jog is before sunrise.",
        "I watch birds at sunset.",
        "Em qual horário gosto de correr?",
    ),
    (
        "cross-language",
        "Guardo as chaves de reserva no vaso de barro.",
        "O vaso de vidro caiu no chão.",
        "Where are the spare keys kept?",
    ),
    (
        "cross-language",
        "We nicknamed the imaginary submarine Teacup.",
        "A porcelain cup broke during breakfast.",
        "Qual era o apelido do nosso submarino imaginário?",
    ),
    (
        "cross-language",
        "O aniversário da minha irmã é em março.",
        "Em junho meu irmão vai se casar.",
        "When is my sister's birthday?",
    ),
    (
        "cross-language",
        "My first job was repairing watches.",
        "My father repaired kitchen appliances.",
        "Qual foi meu primeiro emprego?",
    ),
]

import random
import os

if os.environ.get("ELLIE_FOLLOWUP") == "1":
    CASES = [
        (
            "exact",
            "The 4B room needs lamp part RZ-19.",
            "Lamp part RZ-190 goes in room 2C.",
            "Where should we put RZ-19?",
        ),
        (
            "exact",
            "The command to refresh the staging schema is orbit_sync.",
            "The production command is orbit_backup.",
            "Which environment uses orbit_sync?",
        ),
        (
            "exact",
            "Our band performed The Ivory Road at the spring fair.",
            "We played The River Road at the autumn fair.",
            "When did we perform The Ivory Road?",
        ),
        (
            "exact",
            "The replacement filter takes size P50.",
            "P500 is the part number of the old filter.",
            "What takes P50?",
        ),
        (
            "paraphrase",
            "I usually write my grocery list on the train home.",
            "I wrote a letter to my brother on the train.",
            "When do I plan my supermarket purchases?",
        ),
        (
            "paraphrase",
            "The landlord forbids dogs in our apartment.",
            "My neighbor walks dogs every morning.",
            "Why can't I own a puppy where I live?",
        ),
        (
            "paraphrase",
            "I prefer to read the final chapter before starting a novel.",
            "I started writing a novel last November.",
            "Which part of a book do I look at first?",
        ),
        (
            "paraphrase",
            "I play the cello at weddings on weekends.",
            "I photograph birds on weekends.",
            "What instrument do I perform with at marriage ceremonies?",
        ),
        (
            "cross-language",
            "I miss the scent of orange trees after the rain.",
            "I dislike walking in the rain.",
            "Que cheiro me dá saudade?",
        ),
        (
            "cross-language",
            "Uso a panela de ferro para fazer pão.",
            "Minha avó usava uma panela de barro.",
            "Which pot do I use for baking bread?",
        ),
        (
            "cross-language",
            "My cat is terrified of the vacuum cleaner.",
            "My cat waits by the door at night.",
            "Do que meu gato tem medo?",
        ),
        (
            "cross-language",
            "O trem para a praia sai às nove.",
            "A viagem de ônibus leva uma hora.",
            "When does the beach train depart?",
        ),
    ]


DOCUMENTS = [text for _, target, other, _ in CASES for text in (target, other)]
random.Random(44).shuffle(DOCUMENTS)
