"""
Data Loader Module
==================
Handles ingestion of Reuters-21578 ApteMod corpus.
- Parses cats.txt to map filenames to category labels.
- Reads raw text articles from training/ and test/ directories.
- Returns structured records ready for preprocessing.
"""

import os


def load_category_mapping(cats_path):
    """
    Parse cats.txt to build a mapping of {filepath: [categories]}.
    
    Each line in cats.txt looks like:
        test/14826 trade
        training/1 cocoa
    """
    category_map = {}
    with open(cats_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            filepath = parts[0]  # e.g., "test/14826"
            categories = parts[1:]  # e.g., ["trade"]
            category_map[filepath] = categories
    return category_map


def read_article(filepath):
    """
    Read a single article file and extract title + body.
    
    Convention: first non-empty line = title, rest = body.
    """
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    lines = content.strip().split('\n')
    
    # First non-empty line is the title
    title = ""
    body_lines = []
    found_title = False
    
    for line in lines:
        stripped = line.strip()
        if not found_title and stripped:
            title = stripped
            found_title = True
        elif found_title:
            body_lines.append(line)
    
    body = '\n'.join(body_lines).strip()
    return title, body


def load_dataset(base_path):
    """
    Load the entire Reuters-21578 dataset.
    
    Parameters
    ----------
    base_path : str
        Path to the reuters/reuters/ directory containing
        training/, test/, cats.txt, etc.
    
    Returns
    -------
    list of dict
        Each dict has keys: id, title, body, full_text, categories, 
        primary_category, split
    """
    cats_path = os.path.join(base_path, 'cats.txt')
    category_map = load_category_mapping(cats_path)
    
    articles = []
    article_id = 0
    
    for split in ['training', 'test']:
        split_dir = os.path.join(base_path, split)
        if not os.path.exists(split_dir):
            print(f"  [WARNING] Directory not found: {split_dir}")
            continue
        
        filenames = sorted(os.listdir(split_dir), key=lambda x: int(x) if x.isdigit() else 0)
        
        for filename in filenames:
            filepath = os.path.join(split_dir, filename)
            if not os.path.isfile(filepath):
                continue
            
            # Build the key used in cats.txt
            cat_key = f"{split}/{filename}"
            categories = category_map.get(cat_key, ['unknown'])
            
            title, body = read_article(filepath)
            full_text = f"{title} {body}".strip()
            
            if not full_text:
                continue
            
            articles.append({
                'id': article_id,
                'title': title,
                'body': body,
                'full_text': full_text,
                'categories': categories,
                'primary_category': categories[0] if categories else 'unknown',
                'split': split
            })
            article_id += 1
    
    return articles


if __name__ == '__main__':
    # Quick test
    base = os.path.join(os.path.dirname(__file__), '..', 'reuters', 'reuters')
    data = load_dataset(base)
    print(f"Loaded {len(data)} articles")
    if data:
        sample = data[0]
        print(f"\nSample article:")
        print(f"  Title: {sample['title'][:80]}")
        print(f"  Categories: {sample['categories']}")
        print(f"  Split: {sample['split']}")
        print(f"  Body preview: {sample['body'][:150]}...")
