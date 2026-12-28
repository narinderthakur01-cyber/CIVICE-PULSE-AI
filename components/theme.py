"""
Shared Editorial Municipal Intelligence UI components and CSS for CivicPulse AI.
Restrained charcoal/off-white palette with deep teal (#0F766E) and amber (#D97706) accents.
"""

import streamlit as st


def apply_civic_theme() -> None:
    """Apply clean editorial typography and restrained municipal styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        h1, h2, h3 {
            color: #0F172A;
            letter-spacing: -0.02em;
            font-weight: 700;
        }
        .civic-banner {
            background-color: #1E293B;
            color: #F8FAFC;
            padding: 1.75rem 2rem;
            border-left: 5px solid #0F766E;
            border-radius: 4px;
            margin-bottom: 1.5rem;
        }
        .civic-banner h1 {
            color: #F8FAFC !important;
            margin: 0 0 0.4rem 0;
            font-size: 1.85rem;
        }
        .civic-banner p.civic-subtitle {
            color: #F8FAFC;
            margin: 0 0 0.5rem 0;
            font-size: 1.08rem;
            font-weight: 600;
        }
        .civic-banner p {
            color: #CBD5E1;
            margin: 0;
            font-size: 0.98rem;
            line-height: 1.5;
        }
        .civic-disclaimer {
            background-color: #FEF3C7;
            border-left: 4px solid #D97706;
            color: #78350F;
            padding: 0.75rem 1rem;
            font-size: 0.88rem;
            border-radius: 3px;
            margin-bottom: 1.25rem;
        }
        .civic-panel {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 4px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .civic-badge-high {
            background-color: #FEE2E2; color: #991B1B;
            padding: 2px 8px; border-radius: 3px; font-weight: 600; font-size: 0.8rem;
        }
        .civic-badge-medium {
            background-color: #FEF3C7; color: #92400E;
            padding: 2px 8px; border-radius: 3px; font-weight: 600; font-size: 0.8rem;
        }
        .civic-badge-low {
            background-color: #CCFBF1; color: #115E59;
            padding: 2px 8px; border-radius: 3px; font-weight: 600; font-size: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_auth_status() -> None:
    """Display active session user and logout button in the sidebar."""
    with st.sidebar:
        st.markdown("### CivicPulse AI")
        st.caption("Public Grievance Management & Urban Analytics")
        st.divider()
        user = st.session_state.get("auth_user")
        if user:
            st.markdown(f"**Signed in as:** {user['full_name']}")
            st.caption(f"Role: `{user['role']}` | {user['email']}")
            if st.button("Sign Out", use_container_width=True):
                st.session_state.pop("auth_user", None)
                st.rerun()
        else:
            st.info("Sign in on the **Home** page to access Citizen or Administrator portals.")
        st.divider()
        st.caption(
            "Academic prototype. Not affiliated with any official government agency."
        )
