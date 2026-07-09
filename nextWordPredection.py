import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import deque
import re
import os

# ===== LONG TEXT DIRECTLY IN CODE =====
raw_text = """
To Sherlock Holmes she is always the woman. I have seldom heard him mention her under any other name. 
In his eyes she eclipses and predominates the whole of her sex. It was not that he felt any emotion 
akin to love for Irene Adler. All emotions, and that one particularly, were abhorrent to his cold, 
precise but admirably balanced mind. He was, I take it, the most perfect reasoning and observing 
machine that the world has seen, but as a lover he would have placed himself in a false position. 
He never spoke of the softer passions, save with a gibe and a sneer. They were remarkable things, 
but the most remarkable thing about them was their complete absence from his own character. 
He was a man who had a gift for making the most ordinary events seem extraordinary. His methods 
were unusual, his observations were sharp, and his deductions were always logical. He would sit 
for hours in his armchair, smoking his pipe and thinking deeply about the mysteries that came 
to him. He had a way of looking at a person and knowing everything about them in an instant. 
His eyes would scan a room and find clues that others would miss. He was a master of disguise, 
able to become anyone he wanted to be. He could speak in different accents, change his appearance, 
and blend into any crowd. His mind was like a vast library, filled with information on every 
subject imaginable. He knew about chemistry, anatomy, and criminal law. He was an expert on 
tobacco ashes, handwriting, and footprints. He could tell you the history of a person just by 
looking at their clothes. His companion, Dr. Watson, often marveled at his abilities and wrote 
about them in great detail. Watson was a loyal friend and a good doctor. He had served in the 
military and had seen many things that prepared him for life with Holmes. Together, they solved 
cases that baffled the police. They worked on murders, thefts, and even international conspiracies. 
Holmes would often say that when you have eliminated the impossible, whatever remains, however 
improbable, must be the truth. This was his guiding principle, and it never failed him. He had 
a keen sense of justice and a strong belief in right and wrong. He would not let criminals escape 
their punishment. He was a force for good in a world that often seemed dark and dangerous. 
His reputation grew with each case he solved. People from all over the world sought his help. 
He would take on cases that seemed hopeless and find a way to solve them. His logic was flawless, 
and his determination was unwavering. He was not a man who gave up easily. He would work day 
and night until he found the answer. He was a true genius, and his name will never be forgotten. 
He is Sherlock Holmes, the world's greatest detective, and his adventures continue to inspire 
and entertain people of all ages. His legacy lives on in the stories that Dr. Watson wrote, 
and in the hearts of those who admire his brilliant mind and his unwavering commitment to 
justice. Holmes once said that there is nothing more deceptive than an obvious fact, and he 
proved this time and time again. He taught us that we should always look deeper, question 
everything, and never assume anything. He was a man of many talents, and he used them all to 
make the world a better place. He remains a symbol of intelligence, perseverance, and 
dedication. His adventures will be read and loved for generations to come.
"""

def clean_and_tokenize(text):
    print("🧹 Tokenizing text corpus...")
    words = re.findall(r'\b\w+\b', text.lower())
    print(f"✅ Total processed words loaded: {len(words):,}")
    return words

word_list = clean_and_tokenize(raw_text)

# ===== PROBABILISTIC WORD TRIE STRUCTURE =====
class WordTrieNode:
    def __init__(self):
        self.children = {}
        self.count = 0

class WordTrie:
    def __init__(self):
        self.root = WordTrieNode()

    def insert_sequence(self, sequence):
        node = self.root
        for word in sequence:
            if word not in node.children:
                node.children[word] = WordTrieNode()
            node = node.children[word]
            node.count += 1

    def get_next_word_probabilities(self, context_word):
        node = self.root
        if context_word in node.children:
            context_node = node.children[context_word]
            total_followers = sum(child.count for child in context_node.children.values())
            
            suggestions = []
            for word, child in context_node.children.items():
                probability = child.count / total_followers
                suggestions.append((word, probability))
                
            return sorted(suggestions, key=lambda x: x[1], reverse=True)
        return []

# ===== BUILD THE MODEL =====
print("🏗️ Building Probabilistic Next-Word Trie Network...")
word_trie = WordTrie()
for i in range(len(word_list) - 1):
    word_trie.insert_sequence([word_list[i], word_list[i+1]])
print("✨ Model construction complete.")

# ===== ENHANCED VISUALIZATION WITH GRAPHS =====
def visualize_next_word_predictions(trie, context_word):
    context_word = context_word.lower().strip()
    predictions = trie.get_next_word_probabilities(context_word)
    
    if not predictions:
        print(f"❌ No training data found following the word '{context_word}'")
        return

    if len(predictions) > 8:
        print(f"   (Displaying top 8 highest probability outputs out of {len(predictions)} total matches)")
        predictions = predictions[:8]

    fig = plt.figure(figsize=(16, 10))
    
    # ===== SUBPLOT 1: Main Network Graph =====
    ax1 = plt.subplot(2, 3, (1, 3))  
    context_x, context_y = 0, 2
    num_predictions = len(predictions)
    x_positions = np.linspace(-5, 5, num_predictions) if num_predictions > 1 else [0]
    
    for i, (pred_word, prob) in enumerate(predictions):
        x = x_positions[i]
        y = -1
        thickness = 2 + (prob * 10)
        color = plt.cm.Blues(0.4 + prob * 0.6)
        ax1.plot([context_x, x], [context_y, y], color=color, linewidth=thickness, alpha=0.7, zorder=1)
        mid_x, mid_y = (context_x + x) / 2, (context_y + y) / 2 + 0.2
        ax1.text(mid_x, mid_y, f"{prob:.1%}", ha='center', va='center', 
                fontsize=9, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    ax1.scatter(context_x, context_y, s=3000, color='orange', edgecolor='black', linewidth=2, zorder=3)
    ax1.text(context_x, context_y, context_word.upper(), ha='center', va='center', 
            fontsize=13, fontweight='bold', zorder=4)
    ax1.text(context_x, context_y - 0.4, "Context", ha='center', va='center', fontsize=8, style='italic', color='gray')
    
    for i, (pred_word, prob) in enumerate(predictions):
        x = x_positions[i]
        y = -1
        size = 1500 + (prob * 1500)
        color = plt.cm.Greens(0.4 + prob * 0.6)
        ax1.scatter(x, y, s=size, color=color, edgecolor='darkgreen', linewidth=2, zorder=3)
        ax1.text(x, y, pred_word.upper(), ha='center', va='center', fontsize=11, fontweight='bold', color='darkgreen', zorder=4)
        ax1.text(x, y - 0.4, f"P={prob:.1%}", ha='center', va='center', fontsize=8, fontweight='bold', 
                color='darkblue', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    total_samples = sum(child.count for _, child in trie.root.children.get(context_word, WordTrieNode()).children.items())
    stats_text = f"Context: '{context_word}'\nDisplayed Nodes: {len(predictions)}\nTotal Graph Choices: {total_samples}"
    ax1.text(-6, 2.5, stats_text, ha='left', va='top', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='gray', alpha=0.9))
    
    # Title removed from here - ax1.set_title line deleted
    ax1.set_xlim(-7, 7)
    ax1.set_ylim(-2.5, 3.5)
    ax1.axis('off')

    # ===== SUBPLOT 2: BAR CHART =====
    ax2 = plt.subplot(2, 3, 4)
    words = [w for w, _ in predictions]
    probs = [p for _, p in predictions]
    colors = plt.cm.Greens(np.linspace(0.3, 0.8, len(predictions)))[::-1]
    
    bars = ax2.bar(words, probs, color=colors, edgecolor='darkgreen', linewidth=1.5)
    ax2.set_xlabel('Next Word', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Probability', fontsize=11, fontweight='bold')
    ax2.set_title(f'📊 Probability Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, max(probs) * 1.2 if probs else 1)
    
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob:.0%}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2.grid(axis='y', alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # ===== SUBPLOT 3: PIE CHART =====
    ax3 = plt.subplot(2, 3, 5)
    explode = [0.05] * len(predictions)
    colors = plt.cm.Set3(np.linspace(0, 1, len(predictions)))
    
    ax3.pie(probs, labels=words, autopct='%1.0f%%', explode=explode,
            colors=colors, shadow=True, startangle=90, textprops={'fontsize': 9, 'fontweight': 'bold'})
    ax3.set_title('🥧 Split Matrix Contribution', fontsize=12, fontweight='bold')

    # ===== SUBPLOT 4: HORIZONTAL BAR CHART =====
    ax4 = plt.subplot(2, 3, 6)
    y_pos = np.arange(len(words))
    colors = plt.cm.Oranges(np.linspace(0.3, 0.8, len(predictions)))
    
    ax4.barh(y_pos, probs, color=colors, edgecolor='darkorange', linewidth=1.5)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(words, fontsize=10)
    ax4.set_xlabel('Probability', fontsize=11, fontweight='bold')
    ax4.set_title('📈 Horizontal Rank Scale', fontsize=12, fontweight='bold')
    ax4.set_xlim(0, max(probs) * 1.2 if probs else 1)
    
    for i, prob in enumerate(probs):
        ax4.text(prob + 0.01, i, f'{prob:.0%}', va='center', fontsize=9, fontweight='bold')
    
    ax4.grid(axis='x', alpha=0.3)

    plt.suptitle(f"🔮 Next-Word Prediction Analysis for '{context_word}'", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.show()

# ===== MAIN INTERACTIVE LOOP =====
print("\n" + "=" * 55)
print("   PROBABILISTIC NEXT-WORD PREDICTOR   ".center(55))
print("=" * 55)
print("Type 'quit' to exit")
print("=" * 55)

available_words = list(word_trie.root.children.keys())
print(f"\n📚 Sample Context Words Available: {', '.join(available_words[:12])}...")

while True:
    try:
        typed_word = input("\n🔍 Enter a single word: ").strip().lower()
        
        if typed_word == 'quit':
            print("\n👋 Goodbye!")
            break
        if not typed_word:
            print("⚠️ Please enter a word!")
            continue
        if " " in typed_word:
            print("⚠️ Please enter a single word only!")
            continue
        
        predictions = word_trie.get_next_word_probabilities(typed_word)
        
        if predictions:
            print(f"\n📊 Statistical distribution for targets trailing '{typed_word}':")
            for word, prob in predictions[:10]: 
                count = word_trie.root.children[typed_word].children[word].count
                print(f"  • '{word}' → {prob:.1%} (count sequence matches: {count})")
            
            print(f"\n🎨 Drawing probability metric distributions...")
            visualize_next_word_predictions(word_trie, typed_word)
        else:
            print(f"❌ No dataset matches found following word: '{typed_word}'")
            
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        break
    except Exception as e:
        print(f"\n❌ Error: {e}")