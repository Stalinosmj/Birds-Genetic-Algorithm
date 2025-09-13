import plotly.graph_objects as go
import pandas as pd
import json

# Data from the provided JSON
data = {
  "components": [
    {"name": "main.py", "type": "entry", "role": "Entry Point & CLI", "x": 6, "y": 8},
    {"name": "world.py", "type": "core", "role": "Simulation Environment", "x": 6, "y": 6},
    {"name": "bird.py", "type": "agent", "role": "Individual Agents", "x": 4, "y": 4},
    {"name": "neural_network.py", "type": "ai", "role": "AI Brain", "x": 2, "y": 4},
    {"name": "genetic_algorithm.py", "type": "evolution", "role": "Evolution Engine", "x": 8, "y": 4},
    {"name": "food.py", "type": "environment", "role": "Resources", "x": 6, "y": 4},
    {"name": "visualizer.py", "type": "interface", "role": "Interactive Display", "x": 10, "y": 6},
    {"name": "data_analyzer.py", "type": "analysis", "role": "Statistics & Analysis", "x": 10, "y": 8},
    {"name": "config.py", "type": "config", "role": "Configuration", "x": 2, "y": 6}
  ],
  "connections": [
    {"from": "main.py", "to": "world.py", "type": "creates"},
    {"from": "main.py", "to": "visualizer.py", "type": "launches"},
    {"from": "main.py", "to": "data_analyzer.py", "type": "uses"},
    {"from": "world.py", "to": "bird.py", "type": "manages"},
    {"from": "world.py", "to": "food.py", "type": "manages"},
    {"from": "world.py", "to": "genetic_algorithm.py", "type": "uses"},
    {"from": "bird.py", "to": "neural_network.py", "type": "contains"},
    {"from": "genetic_algorithm.py", "to": "bird.py", "type": "evolves"},
    {"from": "visualizer.py", "to": "world.py", "type": "displays"},
    {"from": "data_analyzer.py", "to": "world.py", "type": "analyzes"},
    {"from": "config.py", "to": "world.py", "type": "configures"},
    {"from": "config.py", "to": "bird.py", "type": "configures"},
    {"from": "config.py", "to": "neural_network.py", "type": "configures"}
  ]
}

# Create dataframes
components_df = pd.DataFrame(data["components"])
connections_df = pd.DataFrame(data["connections"])

# Color mapping for different component types
type_colors = {
    "entry": "#964325",      # Dark orange for entry
    "core": "#5D878F",       # Cyan for core  
    "agent": "#944454",      # Pink-red for agent
    "ai": "#1FB8CD",         # Strong cyan for AI
    "evolution": "#DB4545",  # Bright red for evolution
    "environment": "#2E8B57", # Sea green for environment
    "interface": "#D2BA4C",  # Moderate yellow for interface
    "analysis": "#B4413C",   # Moderate red for analysis
    "config": "#13343B"      # Dark cyan for config
}

# Create the figure
fig = go.Figure()

# Add components as scatter points
for comp_type in components_df['type'].unique():
    subset = components_df[components_df['type'] == comp_type]
    
    fig.add_trace(go.Scatter(
        x=subset['x'],
        y=subset['y'],
        mode='markers+text',
        marker=dict(
            size=25,
            color=type_colors[comp_type],
            line=dict(width=2, color='white')
        ),
        text=subset['name'].str.replace('.py', ''),
        textposition='middle center',
        textfont=dict(size=10, color='white', family='Arial Black'),
        name=comp_type.title(),
        hovertemplate='<b>%{text}.py</b><br>%{customdata}<extra></extra>',
        customdata=subset['role'],
        showlegend=True
    ))

# Create a mapping of component names to coordinates for drawing connections
comp_coords = {}
for _, row in components_df.iterrows():
    comp_coords[row['name']] = (row['x'], row['y'])

# Add connection arrows
for _, conn in connections_df.iterrows():
    from_coords = comp_coords[conn['from']]
    to_coords = comp_coords[conn['to']]
    
    # Add arrow line
    fig.add_trace(go.Scatter(
        x=[from_coords[0], to_coords[0], None],
        y=[from_coords[1], to_coords[1], None],
        mode='lines',
        line=dict(color='rgba(128,128,128,0.6)', width=2),
        showlegend=False,
        hovertemplate=f'{conn["from"]} → {conn["to"]}<br>{conn["type"]}<extra></extra>'
    ))
    
    # Add arrowhead
    dx = to_coords[0] - from_coords[0]
    dy = to_coords[1] - from_coords[1]
    length = (dx**2 + dy**2)**0.5
    
    if length > 0:
        # Normalize direction vector
        dx_norm = dx / length
        dy_norm = dy / length
        
        # Position arrowhead closer to target
        arrow_x = to_coords[0] - dx_norm * 0.3
        arrow_y = to_coords[1] - dy_norm * 0.3
        
        fig.add_trace(go.Scatter(
            x=[arrow_x],
            y=[arrow_y],
            mode='markers',
            marker=dict(
                size=8,
                color='rgba(128,128,128,0.8)',
                symbol='triangle-up',
                angle=-(180/3.14159) * (3.14159/2 - (3.14159 if dx < 0 else 0) - (3.14159 if dy < 0 and dx >= 0 else 0) - (0 if dx >= 0 and dy >= 0 else (3.14159/2 if dx < 0 and dy >= 0 else -3.14159/2)))
            ),
            showlegend=False,
            hoverinfo='skip'
        ))

# Update layout
fig.update_layout(
    title="Learning to Fly Architecture Diagram",
    xaxis=dict(
        showgrid=False,
        showticklabels=False,
        zeroline=False,
        range=[0, 12]
    ),
    yaxis=dict(
        showgrid=False, 
        showticklabels=False,
        zeroline=False,
        range=[2, 10]
    ),
    plot_bgcolor='rgba(0,0,0,0)',
    paper_bgcolor='rgba(0,0,0,0)',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.05,
        xanchor='center',
        x=0.5,
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='rgba(0,0,0,0.2)',
        borderwidth=1
    ),
    showlegend=True,
    hovermode='closest'
)

fig.update_xaxes(fixedrange=True)
fig.update_yaxes(fixedrange=True)

# Save the chart
fig.write_image("learning_to_fly_architecture.png", width=1200, height=800, scale=2)