import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import math

# Data from the provided JSON with exact colors
phases = [
    {"name": "Initial Pop", "step": 1, "color": "#FF6B6B", "description": "100 birds random weights"},
    {"name": "Simulation", "step": 2, "color": "#4ECDC4", "description": "5000 steps navigation"},
    {"name": "Fitness Eval", "step": 3, "color": "#45B7D1", "description": "Score food & survival"},
    {"name": "Selection", "step": 4, "color": "#96CEB4", "description": "Tournament select best"},
    {"name": "Crossover", "step": 5, "color": "#FFEAA7", "description": "Combine parent networks"},
    {"name": "Mutation", "step": 6, "color": "#DDA0DD", "description": "Random 1% changes"},
    {"name": "New Gen", "step": 7, "color": "#98D8C8", "description": "Replace population"},
    {"name": "Evolution", "step": 8, "color": "#F7DC6F", "description": "Repeat & improve"}
]

improvements = [
    {"generation": 0, "fitness": 12.5},
    {"generation": 10, "fitness": 45.8},
    {"generation": 20, "fitness": 78.2},
    {"generation": 50, "fitness": 156.7},
    {"generation": 100, "fitness": 245.3}
]

# Create subplots: main flowchart and fitness timeline
fig = make_subplots(
    rows=2, cols=1,
    row_heights=[0.75, 0.25],
    subplot_titles=('Genetic Algorithm Evolution Cycle', 'Fitness Progress'),
    vertical_spacing=0.1
)

# Create circular positions for the phases
n_phases = len(phases)
angles = [2 * math.pi * i / n_phases - math.pi/2 for i in range(n_phases)]  # Start from top
radius = 2.5

# Calculate positions
x_pos = [radius * math.cos(angle) for angle in angles]
y_pos = [radius * math.sin(angle) for angle in angles]

# Add arrows between phases
for i in range(n_phases):
    next_i = (i + 1) % n_phases
    
    # Calculate arrow positions
    start_x, start_y = x_pos[i], y_pos[i]
    end_x, end_y = x_pos[next_i], y_pos[next_i]
    
    # Shorten the arrow to not overlap with circles
    arrow_start_x = start_x + 0.35 * (end_x - start_x)
    arrow_start_y = start_y + 0.35 * (end_y - start_y)
    arrow_end_x = start_x + 0.65 * (end_x - start_x)
    arrow_end_y = start_y + 0.65 * (end_y - start_y)
    
    # Add arrow line
    fig.add_trace(go.Scatter(
        x=[arrow_start_x, arrow_end_x],
        y=[arrow_start_y, arrow_end_y],
        mode='lines',
        line=dict(color='#666666', width=3),
        showlegend=False,
        hoverinfo='skip'
    ), row=1, col=1)
    
    # Add arrowhead
    arrow_dx = arrow_end_x - arrow_start_x
    arrow_dy = arrow_end_y - arrow_start_y
    arrow_length = math.sqrt(arrow_dx**2 + arrow_dy**2)
    
    if arrow_length > 0:
        # Normalize arrow direction
        arrow_dx /= arrow_length
        arrow_dy /= arrow_length
        
        # Create arrowhead
        head_length = 0.2
        head_angle = 0.6
        
        head_x1 = arrow_end_x - head_length * (arrow_dx * math.cos(head_angle) + arrow_dy * math.sin(head_angle))
        head_y1 = arrow_end_y - head_length * (arrow_dy * math.cos(head_angle) - arrow_dx * math.sin(head_angle))
        head_x2 = arrow_end_x - head_length * (arrow_dx * math.cos(-head_angle) + arrow_dy * math.sin(-head_angle))
        head_y2 = arrow_end_y - head_length * (arrow_dy * math.cos(-head_angle) - arrow_dx * math.sin(-head_angle))
        
        fig.add_trace(go.Scatter(
            x=[head_x1, arrow_end_x, head_x2],
            y=[head_y1, arrow_end_y, head_y2],
            mode='lines',
            line=dict(color='#666666', width=3),
            fill='toself',
            fillcolor='#666666',
            showlegend=False,
            hoverinfo='skip'
        ), row=1, col=1)

# Add phase circles with descriptions
for i, phase in enumerate(phases):
    # Main phase circle
    fig.add_trace(go.Scatter(
        x=[x_pos[i]],
        y=[y_pos[i]],
        mode='markers+text',
        marker=dict(size=90, color=phase['color'], line=dict(width=3, color='white')),
        text=[f"<b>{phase['step']}</b><br>{phase['name']}"],
        textposition='middle center',
        textfont=dict(size=11, color='black'),
        hovertext=f"<b>{phase['name']}</b><br>{phase['description']}",
        hoverinfo='text',
        showlegend=False,
        name=phase['name']
    ), row=1, col=1)
    
    # Add description text outside circles
    desc_radius = radius + 0.8
    desc_x = desc_radius * math.cos(angles[i])
    desc_y = desc_radius * math.sin(angles[i])
    
    fig.add_trace(go.Scatter(
        x=[desc_x],
        y=[desc_y],
        mode='text',
        text=[phase['description']],
        textfont=dict(size=9, color='#333333'),
        showlegend=False,
        hoverinfo='skip'
    ), row=1, col=1)

# Add center text showing key metrics with neural network representation
fig.add_trace(go.Scatter(
    x=[0],
    y=[0],
    mode='text',
    text=['<b>AI Evolution</b><br>🧠 Neural Net<br>👁️ Vision: 5 rays<br>⚖️ Weights: 178<br>🧬 Pop: 100'],
    textfont=dict(size=10, color='#333333'),
    showlegend=False,
    hoverinfo='skip'
), row=1, col=1)

# Add fitness improvement timeline
generations = [imp['generation'] for imp in improvements]
fitness_scores = [imp['fitness'] for imp in improvements]

fig.add_trace(go.Scatter(
    x=generations,
    y=fitness_scores,
    mode='lines+markers',
    line=dict(color='#1FB8CD', width=3),
    marker=dict(size=8, color='#1FB8CD'),
    name='Fitness Score',
    hovertemplate='Gen %{x}: %{y:.1f}<extra></extra>'
), row=2, col=1)

# Add trend line
fig.add_trace(go.Scatter(
    x=generations,
    y=fitness_scores,
    mode='lines',
    line=dict(color='#DB4545', width=2, dash='dot'),
    name='Trend',
    showlegend=False,
    hoverinfo='skip'
), row=2, col=1)

# Update layout
fig.update_layout(
    title='Learning to Fly: GA Evolution Process',
    showlegend=False,
    plot_bgcolor='white',
    paper_bgcolor='white',
    font=dict(family='Arial', size=12)
)

# Update subplot axes
fig.update_xaxes(visible=False, range=[-4, 4], row=1, col=1)
fig.update_yaxes(visible=False, range=[-4, 4], row=1, col=1)

fig.update_xaxes(title_text='Generation', row=2, col=1)
fig.update_yaxes(title_text='Fitness Score', row=2, col=1)

fig.update_traces(cliponaxis=False)

# Save the chart
fig.write_image('genetic_algorithm_flowchart.png', width=900, height=1000, scale=2)