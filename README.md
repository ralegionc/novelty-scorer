# How new is an idea?

Ask an AI for a research idea and you'll get one that sounds great. But is it *new*? Or has somebody done it already, or does the AI suggest the same thing to everyone?

"New" is hard to measure, because it can mean different things. So this project uses **three separate measurements**, and has a fourth step in which people check whether the numbers make sense.

## Turning ideas into points on a map

A computer can't compare meanings directly. First, a model turns each text into a list of numbers, called an **embedding**. You can imagine it as a place on a map: similar texts are close together.

## The three measurements

**1. How far is it from everything that exists?** I have a collection of real research summaries. If your idea lands right beside one of them, it isn't new. If it stands alone, it might be.

**2. Is the combination unusual?** Most good ideas mix known things. Bread is known and so is a machine, but the bread machine was new once. So I count which topics appear together in the collection. If two have never met before, the score goes up.

**3. Is it what the AI always says?** I let the AI answer the same question many times and group the answers. If your idea is in the largest group, it's the AI's standard answer. If it stands alone, it's unusual, at least for this AI.

Every score lies between 0 and 1.

## Why three aren't enough

I could now give you a number like 0.83, and it would look very scientific. But is it *right*?

So there's a fourth step. Several people rate the same ideas without seeing the scores. Then I check two things:

- **Do the people agree with each other?** If not, there's nothing to compare with. This is measured by a number called Krippendorff's alpha.
- **Does my score agree with the people?** Only then is it worth anything.

The code for this is finished. A large study with real people is still to be done, so please don't treat the scores as proven.

## Try it yourself

The demo needs no internet and no large model. It comes with 45 research summaries:

```bash
git clone https://github.com/ralegionc/novelty-scorer
cd novelty-scorer
pip install -r requirements.txt
python scripts/demo.py
```

It uses a simple method that compares words (TF-IDF). For better results, there's a model made for scientific texts:

```bash
pip install sentence-transformers torch
python scripts/demo.py --backend specter
```

## What it can't tell you

- **New isn't the same as good.** "A hat made of soup" is very new.
- **It only knows its collection.** With 45 texts, almost everything looks new. For real use you need thousands, and there's a script that gets them from arXiv.
- **The same idea in different words** can fool it.

## Finding your way around the code

| File | What it does |
|---|---|
| `novelty/axis1_retrieval.py` | Distance from what exists |
| `novelty/axis2_combinatorial.py` | Unusual combinations |
| `novelty/axis3_self_diversity.py` | Unusual for this AI |
| `novelty/validation.py` | The comparison with people |
| `scripts/demo.py` | Shows everything together |

Start with `axis1_retrieval.py`. It's the simplest one.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) explains how the scores are calibrated and how to build your own collection.
