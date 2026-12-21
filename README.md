# Google-Search-Analysis

    You can see the search interest analysis of a particular keyword in Google search
    in this project. You can clone this repo. into your IDE and see the search analysis of any
    keyword using its UI.

## A bit of information according to recent google search interest:
    As of recent estimates(2026), Google
    processes over 13.7 billion searches per day



    Google handles 158,500 searches every
    second, which equals:
        *~ 9.5 million searches per minute
        *~ 570.8 million searches per hour
        *~ 13.7 billion searches per day
        *~ 416.7 billion searches per month
        *~ 5 trillion searches per year



    Google Trends data represents a very reliable proxy
    for public interest, making ideal for:
        - Measuring real-time consumer demand
        - spotting emerging market trends
        - Conducting competitive or regional search

## You can get answers to all these questions in this project:

    1) First, write a code where, by changing just the keyword, we can search for multiple things.
    2) Top 15 countries where the keywords are searched the most, and also create visual representation of it
    3) A world map needs to be plotted showing the countries that search the keyword most.
    4) We need to extract the time-wise interest of the keyword -- how it trended in different years.
    5) Compare related keywords and plot the graph.
    6) What might the next 12 weeks look like?
    6) Which weeks were unusual?
    7) Which countries have a similar keyword mix?
    8) Does one keyword help predict another?

## Google trend was analysed and modeled using following Modelings:

   1) Holt-Winters forecast:
        - What might the next 12 weeks look like?
        - A lower error than the naive forecast is better. If it doesn't win, the notebook uses the naive one.

    2) STL + Isolation Forest:
        - Which weeks were unusual?
        - Red dots are candidates to check against the news. It's set to flag about 3%, so it will flag some even in a quiet series.

    3) K-Means clustering:
        - Which countries have a similar keyword mix?
        - A silhouette score nearer 1 means clearer groups. A low score means the groups are weak.

    4) Granger lead-lag:
        - Does one keyword help predict another?
        - An adjusted p below 0.05 suggests it might. It doesn't show cause.