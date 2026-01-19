"""
Power Market Analysis Dashboard with Panel and Plotly
GridStatus API Integration for LMP and Power Pricing Data

A flexible dashboard for analyzing power prices and energy data with:
- User-specified ISO/market selection (CAISO, ERCOT, MISO, NYISO, PJM, ISONE, SPP)
- Date range selection for historical analysis
- Hourly pricing visualization with tiled layout (3 months per row)
- Hourly breakdown with daily price lines and monthly average overlay
- Linked X/Y axis zoom across all charts
- Uncertainty bands (std dev) around monthly average price
- Toggle button to show/hide uncertainty bands
- Support for multiple pricing metrics (LMP, Day-Ahead, Real-Time, etc.)
- Pandas groupby-based data processing
- Material Design template with sidebar layout
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from gridstatusio import GridStatusClient
import panel as pn
from typing import Tuple

# Enable Panel extensions FIRST
pn.extension('plotly')

client = GridStatusClient("7bdc73117d1c47f3b3ded0b0b684c6fd")

# ============================================================================
# SUPPORTED MARKETS AND DATA
# ============================================================================

# Available ISOs and their supported markets
ISO_CONFIG = {
    'CAISO': {
        'markets': ["caiso_lmp_real_time_15_min", "caiso_lmp_day_ahead_hourly"],
        'default_market': "caiso_lmp_day_ahead_hourly",
        'locations': ['TH_NP15_GEN-APND', 'TH_SP15_GEN-APND', 'TH_ZP26_GEN-APND'],
        "timezone": "America/Los_Angeles",
    },
    'ERCOT': {
        'markets': ["ercot_spp_real_time_15_min", "spp_lmp_day_ahead_hourly"],
        'default_market': "ercot_spp_real_time_15_min",
        'locations': ['HB_NORTH', 'HB_SOUTH', 'HB_WEST'],  # Hubs
        "timezone": "US/Central",
    },
    'PJM': {
        'markets': ["pjm_lmp_real_time_hourly", "pjm_lmp_day_ahead_hourly"],
        'default_market': "pjm_lmp_day_ahead_hourly",
        'locations': ['Western Hub', 'Eastern Hub'],
        "timezone": "US/Eastern",
    },
    'NYISO': {
        'markets': ["nyiso_lmp_real_time_hourly", "nyiso_lmp_day_ahead_hourly"],
        'default_market': "nyiso_lmp_day_ahead_hourly",
        'locations': ['Zone J', 'Zone K', 'Zone F', 'Zone G'],
        "timezone": "US/Eastern",
    },
    'ISONE': {
        'markets': ["isone_lmp_real_hourly", "isone_lmp_day_ahead_hourly"],
        'default_market': "isone_lmp_day_ahead_hourly",
        'locations': ['Mass Hub'],
        "timezone": "US/Eastern",
    },
}

# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================


def query_lmp_data(iso_name: str, start_date: str, end_date: str, market: str = None, 
                    locations: list = None, verbose: bool = False) -> pd.DataFrame:
    """
    Query LMP (Locational Marginal Price) data from GridStatus.
    
    Args:
        iso_name: ISO name (e.g., 'CAISO', 'ERCOT')
        start_date: Start date as string (YYYY-MM-DD format)
        end_date: End date as string (YYYY-MM-DD format)
        market: Market to query (DAY_AHEAD_HOURLY, REAL_TIME_5_MIN, etc.)
        locations: List of location names to query. If None, uses ISO defaults
        verbose: Print verbose output
        
    Returns:
        DataFrame with DatetimeIndex and price columns for each location
        
    Raises:
        ValueError: If data download fails or dates are invalid
    """
    if iso_name not in ISO_CONFIG:  
        raise ValueError(f"Unsupported ISO: {iso_name}")
    
    try:    
        # Get ISO instance
        iso = ISO_CONFIG[iso_name]
        
        # Use default market if not specified
        if market is None:
            market = ISO_CONFIG[iso_name]['default_market']
        
        timezone = ISO_CONFIG[iso_name].get('timezone', "America/New_York")
            
        # Use default locations if not specified
        if locations is None:
            locations = ISO_CONFIG[iso_name]['locations']
        
        print(f"✓ Querying {iso_name} {market} LMP data")
        print(f"  Date range: {start_date} to {end_date}")
        if locations:
            print(f"  Locations: {locations}")
        
        # Query LMP data        
        df = client.get_dataset(
            dataset=market,
            start=start_date,
            end=end_date,
            filter_column = "location",
            filter_value = locations,
            filter_operator="in",
            timezone=timezone,
        )        
        if df.empty:
            raise ValueError(f"No LMP data found for {iso_name} in date range")
        df.index = df.interval_start_local
        
        print(f"✓ Successfully loaded {len(df)} records for {iso_name}")
        print(f"  Columns: {list(df.columns)}")
        
        return df
        
    except Exception as e:
        raise ValueError(f"Error querying LMP data: {str(e)}")


def prepare_monthly_price_data(df: pd.DataFrame, location: str) -> dict:
    """
    Prepare hourly price data grouped by month for visualization.
    
    Uses pandas groupby to create monthly summaries where each month contains:
    - Daily price lines (hourly values within each day)
    - Monthly average price line
    - Uncertainty bands (standard deviation)
    
    Args:
        df: DataFrame with DatetimeIndex and price column
        location: Column name for the location/pricing point
        
    Returns:
        Dictionary with month (YYYY-MM) as keys and monthly data as values
    """
    # Add helper columns for grouping
    df_copy = df.copy()
    
    # Ensure we have a datetime index
    if not isinstance(df_copy.index, pd.DatetimeIndex):
        df_copy.index = pd.DatetimeIndex(df_copy.index)
    
    df_copy['year_month'] = df_copy.index.strftime('%Y-%m')
    df_copy['date'] = df_copy.index.date
    df_copy['hour'] = df_copy.index.hour+1
    
    monthly_data = {}
    
    # Group by month
    for year_month, month_group in df_copy.groupby('year_month'):
        # Group by date within month
        daily_data = {}
        for date_val, day_group in month_group.groupby('date'):
            daily_data[date_val] = day_group[['hour', location]].copy()
        
        # Calculate statistics for each hour
        hourly_stats = month_group.groupby('hour')[location].agg(['mean', 'std', 'min', 'max', 'count'])
        monthly_avg = hourly_stats['mean']
        monthly_std = hourly_stats['std'].fillna(0)  # Handle hours with no variance
        
        monthly_data[year_month] = {
            'daily': daily_data,
            'monthly_avg': monthly_avg,
            'monthly_std': monthly_std,
            'date_range': (month_group.index.min(), month_group.index.max())
        }
    
    # breakpoint()
    return monthly_data


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_price_chart(year_month: str, month_data: dict, location: str, 
                       show_uncertainty: bool = True, iso_name: str = '') -> go.Figure:
    """
    Create a Plotly figure for monthly power prices.
    
    Visualizes:
    - Individual daily price lines (faded)
    - Monthly average price line (bold, prominent color)
    - Uncertainty band (±1 std dev) around average
    
    Args:
        year_month: Month identifier (YYYY-MM format)
        month_data: Dictionary with 'daily', 'monthly_avg', 'monthly_std' keys
        location: Location/hub name
        show_uncertainty: Whether to display uncertainty bands
        iso_name: ISO name for title
        
    Returns:
        Plotly Figure object with linked axes
    """
    fig = go.Figure()
    
    # Extract data
    daily_data = month_data['daily']
    monthly_avg = month_data['monthly_avg']
    monthly_std = month_data['monthly_std']
    
    # Add daily lines (faded)
    num_days = len(daily_data)
    for idx, (date_val, day_df) in enumerate(daily_data.items()):
        day_df_sorted = day_df.sort_values('hour')
        
        fig.add_trace(go.Scatter(
            x=day_df_sorted['hour'],
            y=day_df_sorted[location],
            mode='lines',
            name=str(date_val),
            line=dict(color='rgba(100, 150, 200, 0.6)', width=1),
            hovertemplate=f"<b>{date_val}</b><br>Hour: %{{x}}<br>Price: $%{{y:.2f}}/MWh<extra></extra>",
            showlegend=False
        ))
    
    # Sort data for plotting
    monthly_avg_sorted = monthly_avg.sort_index()
    monthly_std_sorted = monthly_std.sort_index()
    
    # Calculate uncertainty band (±1 std dev)
    upper_band = monthly_avg_sorted + monthly_std_sorted
    lower_band = monthly_avg_sorted - monthly_std_sorted
    
    # Add uncertainty band as filled area (if enabled)
    if show_uncertainty:
        # Add upper band (invisible, for fill)
        fig.add_trace(go.Scatter(
            x=monthly_avg_sorted.index,
            y=upper_band.values,
            mode='lines',
            name='Upper Uncertainty',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # Add lower band with fill
        fig.add_trace(go.Scatter(
            x=monthly_avg_sorted.index,
            y=lower_band.values,
            mode='lines',
            name='Lower Uncertainty',
            line=dict(width=0),
            fillcolor='rgba(46, 134, 171, 0.2)',  # Semi-transparent blue
            fill='tonexty',
            showlegend=False,
            hovertemplate="<b>Uncertainty Band</b><br>Hour: %{x}<br>Range: $%{y:.2f}/MWh<extra></extra>",
            hoverinfo='y'
        ))
    
    # Add monthly average line (bold, prominent)
    fig.add_trace(go.Scatter(
        x=monthly_avg_sorted.index,
        y=monthly_avg_sorted.values,
        mode='lines+markers',
        name='Monthly Average',
        line=dict(color='#2E86AB', width=3),
        marker=dict(size=6, color='#2E86AB'),
        hovertemplate="<b>Average</b><br>Hour: %{x}<br>Price: $%{y:.2f}/MWh<extra></extra>",
        showlegend=True
    ))
    
    # Update layout
    fig.update_layout(
        title=dict(text=f"{iso_name} - {location} - {year_month} ({num_days} days)", font=dict(size=12)),
        xaxis_title="Hour of Day",
        yaxis_title="LMP ($/MWh)",
        hovermode='x unified',
        height=350,
        width=400,
        template='plotly_white',
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)', font=dict(size=9)),
        xaxis=dict(
            rangeslider=dict(visible=False),
            type='linear',
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200,200,200,0.2)'
        ),
        yaxis=dict(
            type='linear',
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200,200,200,0.2)'
        ),
        plot_bgcolor='rgba(240,240,240,0.5)',
        paper_bgcolor='white',
        font=dict(size=10),
        # Make hover box more readable
        hoverlabel=dict(
            bgcolor='white',
            font_size=12,
            namelength=-1
        )
    )
    
    return fig


# ============================================================================
# PANEL APP SETUP
# ============================================================================

# Input widgets for sidebar
iso_select = pn.widgets.Select(
    name='ISO',
    options=list(ISO_CONFIG.keys()),
    value='CAISO',
    width=200
)

location_select = pn.widgets.Select(
    name='Location',
    options=ISO_CONFIG["CAISO"]['locations'],
    value=ISO_CONFIG["CAISO"]['locations'][0],
    width=200
)

market_select = pn.widgets.Select(
    name='Market',
    options=ISO_CONFIG["CAISO"]['markets'],
    value=ISO_CONFIG["CAISO"]['markets'][0],
    width=200
)

def on_iso_select(event):
    iso_name = iso_select.value
    location_select.options = ISO_CONFIG[iso_name]['locations']
    location_select.value = ISO_CONFIG[iso_name]['locations'][0]
    market_select.options = ISO_CONFIG[iso_name]['markets']
    market_select.value = ISO_CONFIG[iso_name]['markets'][0]
    
iso_select.param.watch(on_iso_select, 'value')    
    
start_date_input = pn.widgets.DatePicker(
    name='Start Date',
    value=datetime.now().date() - timedelta(days=90),
    width=200
)

end_date_input = pn.widgets.DatePicker(
    name='End Date',
    value=datetime.now().date(),
    width=200
)

description_input = pn.widgets.TextInput(
    name='Description (optional)',
    value='Power market analysis',
    placeholder='Add notes about this analysis',
    width=200
)

# Price component selector
price_component_select = pn.widgets.Select(
    name='Price Component',
    options=['lmp', 'energy', 'congestion', 'loss', 'ghg'],
    value='lmp',
    width=200
)

# Toggle button for uncertainty bands
show_uncertainty = pn.widgets.Checkbox(
    name='Show Uncertainty Band (±1σ)',
    value=True,
    width=200
)

# Query button
query_button = pn.widgets.Button(
    name='Run Query',
    button_type='primary',
    width=200
)

# Status message
status_message = pn.pane.Markdown("Ready to analyze power prices. Select ISO and click 'Run Query'.")

# Results container
charts_container = pn.Column()
data_info = pn.pane.Markdown("")

# Store chart references
chart_figures = []

# ============================================================================
# EVENT HANDLERS
# ============================================================================

def on_query_click(event):
    """Handle query button click - fetch data and create visualizations."""
    global chart_figures
    chart_figures = []
    
    status_message.object = "⏳ Loading power price data..."
    charts_container.clear()
    data_info.object = ""
    
    try:
        # Validate inputs
        iso = iso_select.value
        market = market_select.value
        location = location_select.value
        
        # Convert dates to strings
        start_str = start_date_input.value #.strftime('%Y-%m-%d')
        end_str = end_date_input.value # .strftime('%Y-%m-%d')
        print( f"Querying {iso} {market} from {start_str} to {end_str} at {location}" )
        
        if start_date_input.value >= end_date_input.value:
            raise ValueError("Start date must be before end date")
        
        # Query data
        df = query_lmp_data(
            iso_name=iso,
            start_date=start_str,
            end_date=end_str,
            market=market,
            locations=[location],
            verbose=False
        )
        
        
        # Determine which columns are prices (exclude Interval Start, Interval End, etc.)
        price_cols = [col for col in df.columns 
                     if 'interval' not in col.lower() 
                     and df[col].dtype in [np.float64, np.float32, int]]
        
        print(f"Price columns found: {price_cols}")
        if not price_cols:
            raise ValueError("No price data found in results")

        # Stop in debugger to inspect data
        # breakpoint()
        
        # Use the selected price component
        price_component = price_component_select.value
        
        # Check if selected component exists in dataframe
        if price_component not in df.columns:
            raise ValueError(f"Price component '{price_component}' not found in data. Available: {list(df.columns)}")
        
        price_col = price_component
        
        # Prepare monthly data
        monthly_data = prepare_monthly_price_data(df, price_col)
        sorted_months = sorted(monthly_data.keys())
        
        # Display data info
        data_info.object = f"""
### Power Price Analysis Summary
- **Market**: {iso} - {market}
- **Price Point**: {price_col}
- **Date Range**: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}
- **Total Records**: {len(df):,}
- **Months**: {len(monthly_data)}
- **Period Avg**: ${df[price_col].mean():.2f}/MWh
- **Period Min**: ${df[price_col].min():.2f}/MWh
- **Period Max**: ${df[price_col].max():.2f}/MWh

**Note:** Hover over uncertainty band to see price range. Use mouse wheel to zoom, drag to pan. Zoom is linked across all charts.
"""
        
        # Create tiled layout (3 months per row) with linked x-axes
        chart_rows = []
        xaxis_name = "x"  # For linking x-axes across all charts
        
        for i in range(0, len(sorted_months), 3):
            row_months = sorted_months[i:i+3]
            row_charts = []
            
            for idx, month in enumerate(row_months):
                fig = create_price_chart(
                    month,
                    monthly_data[month],
                    price_col,
                    show_uncertainty=show_uncertainty.value,
                    iso_name=iso
                )
                
                # Link x-axis across all charts (all charts share same xaxis)
                if idx > 0:
                    fig.update_xaxes(matches='x')
                
                chart_figures.append(fig)
                plotly_pane = pn.pane.Plotly(fig, sizing_mode='stretch_width')
                row_charts.append(plotly_pane)
            
            chart_rows.append(pn.Row(*row_charts))
        
        # Link xaxes across rows as well
        for fig in chart_figures[1:]:
            fig.update_xaxes(matches=chart_figures[0].xaxis)
        
        # Add all rows to container
        for row in chart_rows:
            charts_container.append(row)
        
        status_message.object = f"✅ Successfully loaded {len(df)} price records for {iso}"
        
    except ValueError as e:
        status_message.object = f"❌ Error: {str(e)}"
    except Exception as e:
        status_message.object = f"❌ Unexpected error: {str(e)}"


def on_uncertainty_toggle(event):
    """Handle uncertainty band toggle - regenerate charts."""
    if chart_figures:
        status_message.object = "⏳ Updating charts..."
        on_query_click(None)


def on_iso_change(event):
    """Update market options when ISO changes."""
    iso = iso_select.value
    available_markets = ISO_CONFIG[iso]['markets']
    market_select.options = available_markets
    market_select.value = ISO_CONFIG[iso]['default_market']


# Attach event handlers
query_button.on_click(on_query_click)
show_uncertainty.param.watch(on_uncertainty_toggle, 'value')
iso_select.param.watch(on_iso_change, 'value')

# ============================================================================
# BUILD MATERIAL TEMPLATE
# ============================================================================

# Create sidebar content
sidebar_content = pn.Column(
    pn.pane.Markdown("## ⚡ Power Market Query"),
    iso_select,
    market_select,
    location_select,
    pn.pane.Markdown("**Note:** Leave location empty to use ISO defaults"),
    start_date_input,
    end_date_input,
    description_input,
    price_component_select,
    pn.layout.Divider(),
    pn.pane.Markdown("## 📈 Chart Options"),
    show_uncertainty,
    pn.layout.Divider(),
    query_button,
    pn.layout.Divider(),
    status_message,
    width=250
)

# Create main content area
main_content = pn.Column(
    pn.pane.Markdown("## Power Price Analysis"),
    data_info,
    charts_container,
    sizing_mode='stretch_width',
    scroll=True
)

# Create Material template
template = pn.template.MaterialTemplate(
    title="⚡ Power Market LMP Analysis",
    header_background="#1f6b3c",  # Energy green
    sidebar=sidebar_content,
    main=main_content
)

template.servable()

# ============================================================================
# TESTING FUNCTIONS
# ============================================================================

if __name__ == "__main__":
    """
    Test the query_lmp_data and prepare_monthly_price_data functions independently.
    
    Usage:
        python power_market_dashboard.py
    """
    print("=" * 70)
    print("POWER MARKET ANALYSIS - STANDALONE TESTING")
    print("=" * 70)
    
    # Test with CAISO data
    iso_name = "CAISO"
    start_date = "2025-01-01"
    end_date = "2025-01-31"
    
    print(f"\nFetching {iso_name} LMP data from {start_date} to {end_date}...")
    
    try:
        df = query_lmp_data(
            iso_name=iso_name,
            start_date=start_date,
            end_date=end_date,
            market=ISO_CONFIG[iso_name]['markets'][0],
            locations=ISO_CONFIG[iso_name]['locations'],
            verbose=False
        )
        
        print(f"\nDataFrame shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst few rows:\n{df.head()}")
        
        # Process monthly data
        if len(df.columns) > 0:
            location = df.columns[0]
            print(f"\nPreparing monthly data for {location}...")
            monthly_data = prepare_monthly_price_data(df, location)
            
            print(f"Months found: {list(monthly_data.keys())}")
            
            for month, data in monthly_data.items():
                num_days = len(data['daily'])
                avg_shape = data['monthly_avg'].shape[0]
                print(f"  {month}: {num_days} days, {avg_shape} hourly values")
        
        print("\n✅ Standalone testing complete!")
        print("To run the dashboard, use: panel serve power_market_dashboard.py")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {str(e)}")
        print("Make sure you have gridstatus installed: pip install gridstatus")
