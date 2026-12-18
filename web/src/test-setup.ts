// jsdom has no layout, so it lacks the scrolling the pages use; a no-op stands in.
Element.prototype.scrollIntoView = function scrollIntoView() {};
